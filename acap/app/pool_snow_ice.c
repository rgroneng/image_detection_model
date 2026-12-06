/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#include <errno.h>
#include <glib-unix.h>
#include <glib.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <syslog.h>

#include "channel_util.h"
#include "event_publisher.h"
#include "model.h"
#include "panic.h"
#include "param_config.h"
#include "pool_logic.h"
#include "vdo-error.h"
#include "vdo-map.h"
#include "vdo-stream.h"
#include "vdo-types.h"

#define DEFAULT_META_PATH "model/model_meta.txt"
#define ACAP_PKG_DIR "/usr/local/packages/pool_snow_ice"

typedef struct app_ctx {
    GMainLoop* loop;
    VdoStream* vdo_stream;
    model_provider_t* model_provider;
    model_tensor_output_t* tensor_outputs;
    size_t num_output_tensors;
    event_publisher_t* event_pub;
    param_config_ctx_t* param_ctx;
    pool_config_t cfg;
    pool_model_quant_t quant;
    pool_debounce_state_t debounce;
    unsigned int stream_w;
    unsigned int stream_h;
    gint64 last_inference_us;
    guint vdo_watch_id;
} app_ctx_t;

static gboolean on_signal(gpointer user_data) {
    app_ctx_t* ctx = (app_ctx_t*)user_data;
    syslog(LOG_INFO, "Shutdown signal received, stopping pool_snow_ice");
    if (ctx->loop) {
        g_main_loop_quit(ctx->loop);
    }
    return G_SOURCE_REMOVE;
}

static bool load_model_quant_meta(const char* meta_path, pool_model_quant_t* quant) {
    if (pool_parse_model_meta_file(meta_path, quant)) {
        return true;
    }
    if (meta_path && meta_path[0] != '/') {
        gchar* pkg_meta = g_build_filename(ACAP_PKG_DIR, meta_path, NULL);
        bool ok         = pool_parse_model_meta_file(pkg_meta, quant);
        g_free(pkg_meta);
        if (ok) {
            return true;
        }
    }
    return false;
}

static VdoStream* create_vdo_stream(unsigned int channel,
                                    VdoFormat format,
                                    VdoResolution res,
                                    unsigned int num_buffers,
                                    double framerate) {
    g_autoptr(VdoMap) vdo_settings = vdo_map_new();
    g_autoptr(GError) error        = NULL;

    if (!vdo_settings) {
        panic("%s: Failed to create VdoMap", __func__);
    }

    VdoPair32u resolution = {
        .w = res.width,
        .h = res.height,
    };

    vdo_map_set_uint32(vdo_settings, "channel", channel);
    vdo_map_set_uint32(vdo_settings, "format", format);
    vdo_map_set_double(vdo_settings, "framerate", framerate);
    vdo_map_set_pair32u(vdo_settings, "resolution", resolution);
    vdo_map_set_uint32(vdo_settings, "buffer.count", num_buffers);
    vdo_map_set_boolean(vdo_settings, "socket.blocking", false);
    vdo_map_set_string(vdo_settings, "image.fit", "scale");

    VdoStream* vdo_stream = vdo_stream_new(vdo_settings, NULL, &error);
    if (!vdo_stream) {
        panic("%s: Failed creating VdoStream: %s", __func__, error->message);
    }
    return vdo_stream;
}

static gboolean on_vdo_frame(gint fd, GIOCondition condition, gpointer user_data) {
    (void)fd;
    (void)condition;
    app_ctx_t* ctx        = (app_ctx_t*)user_data;
    g_autoptr(GError) err = NULL;

    g_autoptr(VdoBuffer) vdo_buf = vdo_stream_get_buffer(ctx->vdo_stream, &err);
    if (!vdo_buf) {
        if (err && g_error_matches(err, VDO_ERROR, VDO_ERROR_NO_DATA)) {
            return G_SOURCE_CONTINUE;
        }
        if (err && vdo_error_is_expected(&err)) {
            syslog(LOG_INFO, "Expected VDO state change: %s", err->message);
            return G_SOURCE_CONTINUE;
        }
        panic("Unexpected VDO get_buffer failure: %s", err ? err->message : "unknown");
    }

    gint64 now_us      = g_get_monotonic_time();
    gint64 interval_us = (gint64)ctx->cfg.inference_interval_ms * 1000;
    if (ctx->last_inference_us != 0 && (now_us - ctx->last_inference_us) < interval_us) {
        if (!vdo_stream_buffer_unref(ctx->vdo_stream, &vdo_buf, &err)) {
            if (!vdo_error_is_expected(&err)) {
                panic("VDO unref error: %s", err ? err->message : "unknown");
            }
        }
        return G_SOURCE_CONTINUE;
    }
    ctx->last_inference_us = now_us;

    pool_crop_rect_t crops[POOL_MAX_TILES];
    size_t num_tiles =
        pool_compute_tile_crops(ctx->stream_w, ctx->stream_h, &ctx->cfg, crops, POOL_MAX_TILES);

    pool_tile_result_t tile_results[POOL_MAX_TILES];
    size_t ok_tiles = 0;

    gint64 t0_us = g_get_monotonic_time();
    for (size_t i = 0; i < num_tiles; i++) {
        if (!model_run_tile_inference(ctx->model_provider, vdo_buf, &crops[i])) {
            continue;
        }
        if (!model_get_tensor_output_info(ctx->model_provider, 0, &ctx->tensor_outputs[0])) {
            panic("Failed reading inference output tensor");
        }
        if (pool_decode_output_tensor(ctx->tensor_outputs[0].data,
                                      ctx->tensor_outputs[0].size,
                                      &ctx->quant,
                                      ctx->cfg.confidence_threshold_pct,
                                      &tile_results[ok_tiles])) {
            ok_tiles++;
        }
    }
    gint64 elapsed_ms = (g_get_monotonic_time() - t0_us) / 1000;

    if (ok_tiles > 0) {
        pool_frame_summary_t summary;
        pool_aggregate_tiles(tile_results, ok_tiles, &ctx->cfg, &summary);
        bool alert_changed = pool_debounce_update(&ctx->debounce, &summary, &ctx->cfg);

        const char* dom_name = pool_class_name(summary.dominant_class);
        syslog(LOG_INFO,
               "surface=%s coverage=%.1f%% (%d/%d tiles) conf=%.2f alert=%s infer=%lldms",
               dom_name,
               summary.coverage_pct,
               summary.affected_tiles,
               summary.total_tiles,
               summary.max_hazard_confidence,
               ctx->debounce.alert_active ? "ACTIVE" : "CLEAR",
               (long long)elapsed_ms);

        if (alert_changed) {
            event_publisher_send_alert(ctx->event_pub, ctx->debounce.alert_active);
        }
        event_publisher_send_status(
            ctx->event_pub, dom_name, summary.coverage_pct, summary.max_hazard_confidence);
    }

    if (!vdo_stream_buffer_unref(ctx->vdo_stream, &vdo_buf, &err)) {
        if (!vdo_error_is_expected(&err)) {
            panic("Unexpected VDO buffer unref failure: %s", err ? err->message : "unknown");
        }
    }
    return G_SOURCE_CONTINUE;
}

int main(int argc, char** argv) {
    openlog("pool_snow_ice", LOG_PID | LOG_CONS, LOG_USER);
    if (argc < 3 || argc > 4) {
        syslog(LOG_ERR, "Usage: %s DEVICENAME MODEL_PATH [META_PATH]", argv[0]);
        closelog();
        return EXIT_FAILURE;
    }

    const char* device_name = argv[1];
    const char* model_file  = argv[2];
    const char* meta_file   = (argc == 4) ? argv[3] : DEFAULT_META_PATH;

    app_ctx_t ctx = {0};
    pool_config_init_defaults(&ctx.cfg);
    pool_debounce_init(&ctx.debounce);
    if (load_model_quant_meta(meta_file, &ctx.quant)) {
        syslog(LOG_INFO,
               "Loaded quant meta from %s (scale=%.6f, zp=%d, is_int8=%d)",
               meta_file,
               (double)ctx.quant.scale,
               ctx.quant.zero_point,
               ctx.quant.is_int8 ? 1 : 0);
    } else {
        syslog(LOG_INFO, "Using default uint8 quantization (scale=1/256, zp=0)");
    }

    ctx.param_ctx = param_config_new(&ctx.cfg);
    ctx.event_pub = event_publisher_new();

    ctx.model_provider = model_provider_new(model_file, device_name, &ctx.num_output_tensors);
    if (!ctx.model_provider || ctx.num_output_tensors == 0) {
        panic("Failed initializing model provider");
    }
    ctx.tensor_outputs = calloc(ctx.num_output_tensors, sizeof(model_tensor_output_t));
    if (!ctx.tensor_outputs) {
        panic("Failed allocating tensor_outputs");
    }

    unsigned int vdo_channel = channel_util_get_first_input_channel();
    uint32_t rotation        = channel_util_get_image_rotation(vdo_channel);
    VdoPair32u ar            = channel_util_get_aspect_ratio(vdo_channel);

    unsigned int target_w = 640u;
    unsigned int target_h = 360u;
    if (ar.w > 0 && ar.h > 0) {
        target_h = ((target_w * ar.h) / ar.w) & ~1u;
        if (target_h < 240u) {
            target_h = 240u;
        }
    }

    VdoResolution req_res    = {.width = target_w, .height = target_h};
    VdoResolution chosen_req = req_res;
    VdoFormat chosen_format  = VDO_FORMAT_YUV;

    channel_util_choose_stream_resolution(
        vdo_channel, req_res, &chosen_req, rotation, &chosen_format);

    ctx.vdo_stream = create_vdo_stream(vdo_channel, chosen_format, chosen_req, 2u, 2.0);
    g_autoptr(GError) vdo_err        = NULL;
    g_autoptr(VdoMap) vdo_info       = vdo_stream_get_info(ctx.vdo_stream, &vdo_err);
    if (!vdo_info) {
        panic("Failed getting VdoStream info: %s", vdo_err ? vdo_err->message : "unknown");
    }
    ctx.stream_w = vdo_map_get_uint32(vdo_info, "width", chosen_req.width);
    ctx.stream_h = vdo_map_get_uint32(vdo_info, "height", chosen_req.height);

    int vdo_fd = vdo_stream_get_fd(ctx.vdo_stream, &vdo_err);
    if (vdo_fd < 0) {
        panic("Failed getting VdoStream fd: %s", vdo_err ? vdo_err->message : "unknown");
    }
    if (!vdo_stream_start(ctx.vdo_stream, &vdo_err)) {
        panic("Failed starting VdoStream: %s", vdo_err ? vdo_err->message : "unknown");
    }
    model_provider_update_image_metadata(ctx.model_provider, vdo_info);

    ctx.loop = g_main_loop_new(NULL, FALSE);
    g_unix_signal_add(SIGTERM, on_signal, &ctx);
    g_unix_signal_add(SIGINT, on_signal, &ctx);
    ctx.vdo_watch_id = g_unix_fd_add(vdo_fd, G_IO_IN, on_vdo_frame, &ctx);

    syslog(LOG_INFO,
           "Running pool_snow_ice on %ux%u stream (ROI=%d,%d,%d,%d grid=%d)",
           ctx.stream_w,
           ctx.stream_h,
           ctx.cfg.roi_x_pct,
           ctx.cfg.roi_y_pct,
           ctx.cfg.roi_w_pct,
           ctx.cfg.roi_h_pct,
           ctx.cfg.grid_size);

    g_main_loop_run(ctx.loop);

    if (ctx.vdo_watch_id != 0) {
        g_source_remove(ctx.vdo_watch_id);
    }
    if (ctx.vdo_stream) {
        vdo_stream_stop(ctx.vdo_stream);
        g_object_unref(ctx.vdo_stream);
    }
    model_provider_destroy(ctx.model_provider);
    free(ctx.tensor_outputs);
    event_publisher_destroy(ctx.event_pub);
    param_config_destroy(ctx.param_ctx);
    if (ctx.loop) {
        g_main_loop_unref(ctx.loop);
    }
    closelog();
    return EXIT_SUCCESS;
}
