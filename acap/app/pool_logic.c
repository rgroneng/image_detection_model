/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#include "pool_logic.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int clamp_int(int v, int lo, int hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static unsigned int align_even_down(unsigned int v) {
    return v & ~1u;
}

void pool_config_init_defaults(pool_config_t* cfg) {
    if (!cfg) {
        return;
    }
    cfg->roi_x_pct                = 10;
    cfg->roi_y_pct                = 15;
    cfg->roi_w_pct                = 80;
    cfg->roi_h_pct                = 70;
    cfg->grid_size                = 2;
    cfg->confidence_threshold_pct = 60;
    cfg->min_coverage_pct         = 15;
    cfg->alert_confirm_frames     = 3;
    cfg->clear_confirm_frames     = 5;
    cfg->inference_interval_ms    = 2000;
}

void pool_config_clamp(pool_config_t* cfg) {
    if (!cfg) {
        return;
    }
    cfg->roi_x_pct                = clamp_int(cfg->roi_x_pct, 0, 95);
    cfg->roi_y_pct                = clamp_int(cfg->roi_y_pct, 0, 95);
    cfg->roi_w_pct                = clamp_int(cfg->roi_w_pct, 5, 100 - cfg->roi_x_pct);
    cfg->roi_h_pct                = clamp_int(cfg->roi_h_pct, 5, 100 - cfg->roi_y_pct);
    cfg->grid_size                = clamp_int(cfg->grid_size, 1, POOL_MAX_GRID_SIZE);
    cfg->confidence_threshold_pct = clamp_int(cfg->confidence_threshold_pct, 10, 99);
    cfg->min_coverage_pct         = clamp_int(cfg->min_coverage_pct, 1, 100);
    cfg->alert_confirm_frames     = clamp_int(cfg->alert_confirm_frames, 1, 60);
    cfg->clear_confirm_frames     = clamp_int(cfg->clear_confirm_frames, 1, 120);
    cfg->inference_interval_ms    = clamp_int(cfg->inference_interval_ms, 200, 60000);
}

void pool_quant_init_defaults(pool_model_quant_t* quant) {
    if (!quant) {
        return;
    }
    quant->scale      = 1.0f / 256.0f;
    quant->zero_point = 0;
    quant->is_int8    = false;
}

bool pool_parse_model_meta_file(const char* path, pool_model_quant_t* quant) {
    if (!quant) {
        return false;
    }
    pool_quant_init_defaults(quant);
    if (!path || path[0] == '\0') {
        return false;
    }

    FILE* fp = fopen(path, "r");
    if (!fp) {
        return false;
    }

    char line[128];
    bool got_scale = false;
    bool got_zp    = false;
    while (fgets(line, sizeof(line), fp) != NULL) {
        char* eq = strchr(line, '=');
        if (!eq) {
            continue;
        }
        *eq         = '\0';
        char* key   = line;
        char* value = eq + 1;
        while (*key != '\0' && isspace((unsigned char)*key)) {
            key++;
        }
        size_t val_len = strlen(value);
        while (val_len > 0 && isspace((unsigned char)value[val_len - 1])) {
            value[val_len - 1] = '\0';
            val_len--;
        }

        if (strcmp(key, "scale") == 0) {
            char* endptr = NULL;
            float parsed = strtof(value, &endptr);
            if (endptr != value && parsed > 0.0f) {
                quant->scale = parsed;
                got_scale    = true;
            }
        } else if (strcmp(key, "zero_point") == 0) {
            char* endptr = NULL;
            long parsed  = strtol(value, &endptr, 10);
            if (endptr != value && parsed >= -128 && parsed <= 255) {
                quant->zero_point = (int)parsed;
                got_zp            = true;
            }
        } else if (strcmp(key, "is_int8") == 0) {
            quant->is_int8 = (strcmp(value, "1") == 0 || strcmp(value, "true") == 0);
        }
    }

    fclose(fp);
    return got_scale && got_zp;
}

size_t pool_compute_tile_crops(unsigned int frame_w,
                               unsigned int frame_h,
                               const pool_config_t* cfg,
                               pool_crop_rect_t* out_crops,
                               size_t max_crops) {
    if (!cfg || !out_crops || max_crops == 0 || frame_w < POOL_MIN_CROP_SIZE ||
        frame_h < POOL_MIN_CROP_SIZE) {
        return 0;
    }

    pool_config_t c = *cfg;
    pool_config_clamp(&c);

    unsigned int roi_x = (frame_w * (unsigned int)c.roi_x_pct) / 100u;
    unsigned int roi_y = (frame_h * (unsigned int)c.roi_y_pct) / 100u;
    unsigned int roi_w = (frame_w * (unsigned int)c.roi_w_pct) / 100u;
    unsigned int roi_h = (frame_h * (unsigned int)c.roi_h_pct) / 100u;

    if (roi_x > frame_w - POOL_MIN_CROP_SIZE) {
        roi_x = frame_w - POOL_MIN_CROP_SIZE;
    }
    if (roi_y > frame_h - POOL_MIN_CROP_SIZE) {
        roi_y = frame_h - POOL_MIN_CROP_SIZE;
    }

    if (roi_w < POOL_MIN_CROP_SIZE) {
        roi_w = POOL_MIN_CROP_SIZE;
    }
    if (roi_w > frame_w - roi_x) {
        roi_w = frame_w - roi_x;
    }
    if (roi_h < POOL_MIN_CROP_SIZE) {
        roi_h = POOL_MIN_CROP_SIZE;
    }
    if (roi_h > frame_h - roi_y) {
        roi_h = frame_h - roi_y;
    }

    roi_x = align_even_down(roi_x);
    roi_y = align_even_down(roi_y);
    roi_w = align_even_down(roi_w);
    roi_h = align_even_down(roi_h);
    if (roi_w < POOL_MIN_CROP_SIZE) {
        roi_w = POOL_MIN_CROP_SIZE;
    }
    if (roi_h < POOL_MIN_CROP_SIZE) {
        roi_h = POOL_MIN_CROP_SIZE;
    }
    if (roi_x + roi_w > frame_w) {
        roi_w = align_even_down(frame_w - roi_x);
    }
    if (roi_y + roi_h > frame_h) {
        roi_h = align_even_down(frame_h - roi_y);
    }

    unsigned int grid = (unsigned int)c.grid_size;
    size_t count      = 0;

    for (unsigned int row = 0; row < grid; row++) {
        for (unsigned int col = 0; col < grid; col++) {
            if (count >= max_crops) {
                return count;
            }
            unsigned int x0 = roi_x + (roi_w * col) / grid;
            unsigned int x1 = roi_x + (roi_w * (col + 1u)) / grid;
            unsigned int y0 = roi_y + (roi_h * row) / grid;
            unsigned int y1 = roi_y + (roi_h * (row + 1u)) / grid;

            unsigned int x = align_even_down(x0);
            unsigned int y = align_even_down(y0);
            unsigned int w = (x1 > x) ? align_even_down(x1 - x) : 0u;
            unsigned int h = (y1 > y) ? align_even_down(y1 - y) : 0u;

            if (w < POOL_MIN_CROP_SIZE) {
                w = POOL_MIN_CROP_SIZE;
            }
            if (h < POOL_MIN_CROP_SIZE) {
                h = POOL_MIN_CROP_SIZE;
            }

            if (x + w > frame_w) {
                x = (frame_w >= w) ? align_even_down(frame_w - w) : 0u;
                if (x + w > frame_w) {
                    w = align_even_down(frame_w - x);
                }
            }
            if (y + h > frame_h) {
                y = (frame_h >= h) ? align_even_down(frame_h - h) : 0u;
                if (y + h > frame_h) {
                    h = align_even_down(frame_h - y);
                }
            }

            out_crops[count].x   = x;
            out_crops[count].y   = y;
            out_crops[count].w   = w;
            out_crops[count].h   = h;
            out_crops[count].row = (int)row;
            out_crops[count].col = (int)col;
            count++;
        }
    }

    return count;
}

bool pool_decode_output_tensor(const void* data,
                               size_t byte_size,
                               const pool_model_quant_t* quant,
                               int confidence_threshold_pct,
                               pool_tile_result_t* out_result) {
    if (!data || !quant || !out_result || byte_size < POOL_NUM_CLASSES) {
        return false;
    }

    float scale = quant->scale > 0.0f ? quant->scale : (1.0f / 256.0f);
    float sum   = 0.0f;

    for (size_t i = 0; i < POOL_NUM_CLASSES; i++) {
        int raw_val = 0;
        if (quant->is_int8) {
            const int8_t* buf = (const int8_t*)data;
            raw_val           = (int)buf[i];
        } else {
            const uint8_t* buf = (const uint8_t*)data;
            raw_val            = (int)buf[i];
        }
        float p = (float)(raw_val - quant->zero_point) * scale;
        if (p < 0.0f) {
            p = 0.0f;
        }
        if (p > 1.0f) {
            p = 1.0f;
        }
        out_result->probs[i] = p;
        sum += p;
    }

    if (sum > 1e-6f) {
        for (size_t i = 0; i < POOL_NUM_CLASSES; i++) {
            out_result->probs[i] /= sum;
        }
    }

    size_t best_idx = 0;
    for (size_t i = 1; i < POOL_NUM_CLASSES; i++) {
        if (out_result->probs[i] > out_result->probs[best_idx]) {
            best_idx = i;
        }
    }
    out_result->predicted_class = (pool_class_t)best_idx;

    int clamped_thresh     = clamp_int(confidence_threshold_pct, 10, 99);
    float thresh         = (float)clamped_thresh / 100.0f;
    float ice_snow_score = out_result->probs[POOL_CLASS_ICE] + out_result->probs[POOL_CLASS_SNOW];
    out_result->is_hazard =
        ((best_idx > 0 && out_result->probs[best_idx] >= thresh) || (ice_snow_score >= thresh));

    return true;
}

void pool_aggregate_tiles(const pool_tile_result_t* tiles,
                          size_t num_tiles,
                          const pool_config_t* cfg,
                          pool_frame_summary_t* out_summary) {
    if (!out_summary) {
        return;
    }
    memset(out_summary, 0, sizeof(*out_summary));
    out_summary->dominant_class = POOL_CLASS_CLEAR_WATER;

    if (!tiles || !cfg || num_tiles == 0) {
        return;
    }

    int affected     = 0;
    int ice_tiles    = 0;
    int snow_tiles   = 0;
    double best_conf = 0.0;

    for (size_t i = 0; i < num_tiles; i++) {
        if (tiles[i].is_hazard) {
            affected++;
            double hazard_prob = (double)tiles[i].probs[POOL_CLASS_ICE] +
                                 (double)tiles[i].probs[POOL_CLASS_SNOW];
            if (hazard_prob > best_conf) {
                best_conf = hazard_prob;
            }
            if (tiles[i].probs[POOL_CLASS_SNOW] >= tiles[i].probs[POOL_CLASS_ICE]) {
                snow_tiles++;
            } else {
                ice_tiles++;
            }
        }
    }

    double coverage_pct = (100.0 * (double)affected) / (double)num_tiles;
    int min_cov         = clamp_int(cfg->min_coverage_pct, 1, 100);
    bool detected       = (coverage_pct >= (double)min_cov);

    out_summary->total_tiles           = (int)num_tiles;
    out_summary->affected_tiles        = affected;
    out_summary->ice_tiles             = ice_tiles;
    out_summary->snow_tiles            = snow_tiles;
    out_summary->coverage_pct          = coverage_pct;
    out_summary->max_hazard_confidence = best_conf;
    out_summary->hazard_detected       = detected;

    if (!detected) {
        out_summary->dominant_class = POOL_CLASS_CLEAR_WATER;
    } else if (snow_tiles > ice_tiles) {
        out_summary->dominant_class = POOL_CLASS_SNOW;
    } else {
        out_summary->dominant_class = POOL_CLASS_ICE;
    }
}

void pool_debounce_init(pool_debounce_state_t* state) {
    if (!state) {
        return;
    }
    state->alert_active       = false;
    state->consecutive_hazard = 0;
    state->consecutive_clear  = 0;
}

bool pool_debounce_update(pool_debounce_state_t* state,
                          const pool_frame_summary_t* summary,
                          const pool_config_t* cfg) {
    if (!state || !summary || !cfg) {
        return false;
    }

    bool prev_active  = state->alert_active;
    int confirm_limit = clamp_int(cfg->alert_confirm_frames, 1, 60);
    int clear_limit   = clamp_int(cfg->clear_confirm_frames, 1, 120);

    if (summary->hazard_detected) {
        state->consecutive_hazard++;
        state->consecutive_clear = 0;
        if (!state->alert_active && state->consecutive_hazard >= confirm_limit) {
            state->alert_active = true;
        }
    } else {
        state->consecutive_clear++;
        state->consecutive_hazard = 0;
        if (state->alert_active && state->consecutive_clear >= clear_limit) {
            state->alert_active = false;
        }
    }

    return state->alert_active != prev_active;
}

const char* pool_class_name(pool_class_t cls) {
    switch (cls) {
        case POOL_CLASS_CLEAR_WATER:
            return "clear_water";
        case POOL_CLASS_ICE:
            return "ice";
        case POOL_CLASS_SNOW:
            return "snow";
        default:
            return "unknown";
    }
}
