/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define POOL_NUM_CLASSES 3
#define POOL_MAX_GRID_SIZE 4
#define POOL_MAX_TILES (POOL_MAX_GRID_SIZE * POOL_MAX_GRID_SIZE)
#define POOL_MIN_CROP_SIZE 16

typedef enum {
    POOL_CLASS_CLEAR_WATER = 0,
    POOL_CLASS_ICE         = 1,
    POOL_CLASS_SNOW        = 2,
} pool_class_t;

typedef struct pool_config {
    int roi_x_pct;
    int roi_y_pct;
    int roi_w_pct;
    int roi_h_pct;
    int grid_size;
    int confidence_threshold_pct;
    int min_coverage_pct;
    int alert_confirm_frames;
    int clear_confirm_frames;
    int inference_interval_ms;
} pool_config_t;

typedef struct pool_model_quant {
    float scale;
    int zero_point;
    bool is_int8;
} pool_model_quant_t;

typedef struct pool_crop_rect {
    unsigned int x;
    unsigned int y;
    unsigned int w;
    unsigned int h;
    int row;
    int col;
} pool_crop_rect_t;

typedef struct pool_tile_result {
    pool_class_t predicted_class;
    float probs[POOL_NUM_CLASSES];
    bool is_hazard;
} pool_tile_result_t;

typedef struct pool_frame_summary {
    pool_class_t dominant_class;
    bool hazard_detected;
    double coverage_pct;
    double max_hazard_confidence;
    int affected_tiles;
    int total_tiles;
    int ice_tiles;
    int snow_tiles;
} pool_frame_summary_t;

typedef struct pool_debounce_state {
    bool alert_active;
    int consecutive_hazard;
    int consecutive_clear;
} pool_debounce_state_t;

void pool_config_init_defaults(pool_config_t* cfg);
void pool_config_clamp(pool_config_t* cfg);

void pool_quant_init_defaults(pool_model_quant_t* quant);
bool pool_parse_model_meta_file(const char* path, pool_model_quant_t* quant);

size_t pool_compute_tile_crops(unsigned int frame_w,
                               unsigned int frame_h,
                               const pool_config_t* cfg,
                               pool_crop_rect_t* out_crops,
                               size_t max_crops);

bool pool_decode_output_tensor(const void* data,
                               size_t byte_size,
                               const pool_model_quant_t* quant,
                               int confidence_threshold_pct,
                               pool_tile_result_t* out_result);

void pool_aggregate_tiles(const pool_tile_result_t* tiles,
                          size_t num_tiles,
                          const pool_config_t* cfg,
                          pool_frame_summary_t* out_summary);

void pool_debounce_init(pool_debounce_state_t* state);
bool pool_debounce_update(pool_debounce_state_t* state,
                          const pool_frame_summary_t* summary,
                          const pool_config_t* cfg);

const char* pool_class_name(pool_class_t cls);
