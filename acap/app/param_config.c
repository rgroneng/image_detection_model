/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#include "param_config.h"

#include <axsdk/axparameter.h>
#include <glib.h>
#include <stdlib.h>
#include <string.h>
#include <syslog.h>

#define APP_NAME "pool_snow_ice"

struct param_config_ctx {
    AXParameter* handle;
    pool_config_t* target_cfg;
};

typedef struct param_idle_msg {
    param_config_ctx_t* ctx;
    char* short_name;
    char* value;
} param_idle_msg_t;

static void apply_param_value(pool_config_t* cfg, const char* name, const char* value) {
    if (!cfg || !name || !value) {
        return;
    }
    char* endptr = NULL;
    long parsed  = strtol(value, &endptr, 10);
    if (endptr == value) {
        syslog(LOG_WARNING, "Ignoring non-integer value '%s' for parameter %s", value, name);
        return;
    }
    int iv = (int)parsed;

    if (strcmp(name, "RoiX") == 0) {
        cfg->roi_x_pct = iv;
    } else if (strcmp(name, "RoiY") == 0) {
        cfg->roi_y_pct = iv;
    } else if (strcmp(name, "RoiW") == 0) {
        cfg->roi_w_pct = iv;
    } else if (strcmp(name, "RoiH") == 0) {
        cfg->roi_h_pct = iv;
    } else if (strcmp(name, "GridSize") == 0) {
        cfg->grid_size = iv;
    } else if (strcmp(name, "ConfidenceThreshold") == 0) {
        cfg->confidence_threshold_pct = iv;
    } else if (strcmp(name, "MinCoveragePercent") == 0) {
        cfg->min_coverage_pct = iv;
    } else if (strcmp(name, "AlertConfirmFrames") == 0) {
        cfg->alert_confirm_frames = iv;
    } else if (strcmp(name, "ClearConfirmFrames") == 0) {
        cfg->clear_confirm_frames = iv;
    } else if (strcmp(name, "InferenceIntervalMs") == 0) {
        cfg->inference_interval_ms = iv;
    }
    pool_config_clamp(cfg);
}

static gboolean apply_param_idle(gpointer user_data) {
    param_idle_msg_t* msg = (param_idle_msg_t*)user_data;
    if (msg->ctx && msg->ctx->target_cfg) {
        apply_param_value(msg->ctx->target_cfg, msg->short_name, msg->value);
        syslog(LOG_INFO,
               "Updated %s=%s (ROI=%d,%d,%d,%d grid=%d conf=%d%% cov=%d%%)",
               msg->short_name,
               msg->value,
               msg->ctx->target_cfg->roi_x_pct,
               msg->ctx->target_cfg->roi_y_pct,
               msg->ctx->target_cfg->roi_w_pct,
               msg->ctx->target_cfg->roi_h_pct,
               msg->ctx->target_cfg->grid_size,
               msg->ctx->target_cfg->confidence_threshold_pct,
               msg->ctx->target_cfg->min_coverage_pct);
    }
    g_free(msg->short_name);
    g_free(msg->value);
    free(msg);
    return G_SOURCE_REMOVE;
}

static void on_param_changed(const gchar* name, const gchar* value, gpointer user_data) {
    param_config_ctx_t* ctx = (param_config_ctx_t*)user_data;
    const char* short_name  = name;
    const char* prefix      = "root." APP_NAME ".";
    size_t prefix_len       = strlen(prefix);
    if (strncmp(name, prefix, prefix_len) == 0) {
        short_name = name + prefix_len;
    } else {
        const char* dot = strrchr(name, '.');
        if (dot && dot[1] != '\0') {
            short_name = dot + 1;
        }
    }

    param_idle_msg_t* msg = calloc(1, sizeof(param_idle_msg_t));
    if (!msg) {
        return;
    }
    msg->ctx        = ctx;
    msg->short_name = g_strdup(short_name);
    msg->value      = g_strdup(value ? value : "");
    g_idle_add(apply_param_idle, msg);
}

static void load_and_watch_param(param_config_ctx_t* ctx, const char* name) {
    GError* error    = NULL;
    gchar* str_value = NULL;

    if (ax_parameter_get(ctx->handle, name, &str_value, &error)) {
        apply_param_value(ctx->target_cfg, name, str_value);
        g_free(str_value);
    } else {
        syslog(LOG_WARNING,
               "Could not read AXParameter %s (using default): %s",
               name,
               error ? error->message : "unknown");
        g_clear_error(&error);
    }

    if (!ax_parameter_register_callback(ctx->handle, name, on_param_changed, ctx, &error)) {
        syslog(LOG_WARNING,
               "Could not watch AXParameter %s: %s",
               name,
               error ? error->message : "unknown");
        g_clear_error(&error);
    }
}

param_config_ctx_t* param_config_new(pool_config_t* target_cfg) {
    static const char* const kParamNames[] = {
        "RoiX",
        "RoiY",
        "RoiW",
        "RoiH",
        "GridSize",
        "ConfidenceThreshold",
        "MinCoveragePercent",
        "AlertConfirmFrames",
        "ClearConfirmFrames",
        "InferenceIntervalMs",
    };

    param_config_ctx_t* ctx = calloc(1, sizeof(param_config_ctx_t));
    if (!ctx) {
        return NULL;
    }
    ctx->target_cfg = target_cfg;

    GError* error = NULL;
    ctx->handle   = ax_parameter_new(APP_NAME, &error);
    if (!ctx->handle) {
        syslog(LOG_WARNING,
               "ax_parameter_new failed (%s); running with default configuration",
               error ? error->message : "unknown");
        g_clear_error(&error);
        return ctx;
    }

    size_t count = sizeof(kParamNames) / sizeof(kParamNames[0]);
    for (size_t i = 0; i < count; i++) {
        load_and_watch_param(ctx, kParamNames[i]);
    }
    return ctx;
}

void param_config_destroy(param_config_ctx_t* ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->handle) {
        ax_parameter_free(ctx->handle);
    }
    free(ctx);
}
