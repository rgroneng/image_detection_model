/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#include "pool_logic.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_config_defaults_and_clamping(void) {
    pool_config_t cfg;
    pool_config_init_defaults(&cfg);
    assert(cfg.roi_x_pct == 10);
    assert(cfg.roi_y_pct == 15);
    assert(cfg.roi_w_pct == 80);
    assert(cfg.roi_h_pct == 70);
    assert(cfg.grid_size == 2);
    assert(cfg.confidence_threshold_pct == 60);
    assert(cfg.min_coverage_pct == 15);
    assert(cfg.alert_confirm_frames == 3);
    assert(cfg.clear_confirm_frames == 5);
    assert(cfg.inference_interval_ms == 2000);

    cfg.roi_x_pct                = -20;
    cfg.roi_y_pct                = 99;
    cfg.roi_w_pct                = 200;
    cfg.roi_h_pct                = 50;
    cfg.grid_size                = 99;
    cfg.confidence_threshold_pct = 5;
    cfg.min_coverage_pct         = 0;
    cfg.alert_confirm_frames     = 0;
    cfg.clear_confirm_frames     = 999;
    cfg.inference_interval_ms    = 10;

    pool_config_clamp(&cfg);
    assert(cfg.roi_x_pct == 0);
    assert(cfg.roi_y_pct == 95);
    assert(cfg.roi_w_pct == 100);
    assert(cfg.roi_h_pct == 5);
    assert(cfg.grid_size == POOL_MAX_GRID_SIZE);
    assert(cfg.confidence_threshold_pct == 10);
    assert(cfg.min_coverage_pct == 1);
    assert(cfg.alert_confirm_frames == 1);
    assert(cfg.clear_confirm_frames == 120);
    assert(cfg.inference_interval_ms == 200);
}

static void test_compute_tile_crops_even_and_bounded(void) {
    pool_config_t cfg;
    pool_config_init_defaults(&cfg);

    unsigned int widths[]  = {640, 640, 1920, 320};
    unsigned int heights[] = {360, 480, 1080, 240};

    for (size_t r = 0; r < sizeof(widths) / sizeof(widths[0]); r++) {
        unsigned int fw = widths[r];
        unsigned int fh = heights[r];
        for (int grid = 1; grid <= POOL_MAX_GRID_SIZE; grid++) {
            cfg.grid_size = grid;
            pool_crop_rect_t crops[POOL_MAX_TILES];
            size_t count = pool_compute_tile_crops(fw, fh, &cfg, crops, POOL_MAX_TILES);
            assert(count == (size_t)(grid * grid));
            for (size_t i = 0; i < count; i++) {
                assert((crops[i].x % 2u) == 0u);
                assert((crops[i].y % 2u) == 0u);
                assert((crops[i].w % 2u) == 0u);
                assert((crops[i].h % 2u) == 0u);
                assert(crops[i].w >= POOL_MIN_CROP_SIZE);
                assert(crops[i].h >= POOL_MIN_CROP_SIZE);
                assert(crops[i].x + crops[i].w <= fw);
                assert(crops[i].y + crops[i].h <= fh);
            }
        }
    }

    /* Odd-edge ROI near bottom-right corner must remain aligned and in-bounds */
    cfg.roi_x_pct = 93;
    cfg.roi_y_pct = 93;
    cfg.roi_w_pct = 7;
    cfg.roi_h_pct = 7;
    cfg.grid_size = 3;
    pool_crop_rect_t edge_crops[POOL_MAX_TILES];
    size_t edge_count = pool_compute_tile_crops(640, 360, &cfg, edge_crops, POOL_MAX_TILES);
    assert(edge_count == 9);
    for (size_t i = 0; i < edge_count; i++) {
        assert((edge_crops[i].x % 2u) == 0u);
        assert((edge_crops[i].y % 2u) == 0u);
        assert(edge_crops[i].w >= POOL_MIN_CROP_SIZE);
        assert(edge_crops[i].h >= POOL_MIN_CROP_SIZE);
        assert(edge_crops[i].x + edge_crops[i].w <= 640u);
        assert(edge_crops[i].y + edge_crops[i].h <= 360u);
    }
}

static void test_decode_uint8_and_int8_tensors(void) {
    pool_model_quant_t q_u8;
    pool_quant_init_defaults(&q_u8);
    pool_tile_result_t res;

    /* Clear water high confidence */
    uint8_t water_u8[3] = {230, 18, 8};
    assert(pool_decode_output_tensor(water_u8, sizeof(water_u8), &q_u8, 60, &res));
    assert(res.predicted_class == POOL_CLASS_CLEAR_WATER);
    assert(!res.is_hazard);
    assert(res.probs[POOL_CLASS_CLEAR_WATER] > 0.85f);

    /* Mixed ice + snow combining above 60% triggers hazard even when clear_water is plurality */
    uint8_t slush_u8[3] = {90, 88, 78};
    assert(pool_decode_output_tensor(slush_u8, sizeof(slush_u8), &q_u8, 60, &res));
    assert(res.predicted_class == POOL_CLASS_CLEAR_WATER);
    assert(res.is_hazard);

    /* Ice-dominant tile */
    uint8_t ice_u8[3] = {50, 140, 66};
    assert(pool_decode_output_tensor(ice_u8, sizeof(ice_u8), &q_u8, 60, &res));
    assert(res.predicted_class == POOL_CLASS_ICE);
    assert(res.is_hazard);

    /* Signed int8 tensor with zero_point = -128 */
    pool_model_quant_t q_i8 = {.scale = 1.0f / 256.0f, .zero_point = -128, .is_int8 = true};
    int8_t snow_i8[3]       = {-118, -110, 100};
    assert(pool_decode_output_tensor(snow_i8, sizeof(snow_i8), &q_i8, 60, &res));
    assert(res.predicted_class == POOL_CLASS_SNOW);
    assert(res.is_hazard);
}

static void test_aggregate_and_debounce_hysteresis(void) {
    pool_config_t cfg;
    pool_config_init_defaults(&cfg);
    cfg.grid_size            = 2;
    cfg.min_coverage_pct     = 25;
    cfg.alert_confirm_frames = 3;
    cfg.clear_confirm_frames = 5;

    pool_tile_result_t tiles_clear[4];
    memset(tiles_clear, 0, sizeof(tiles_clear));
    for (int i = 0; i < 4; i++) {
        tiles_clear[i].predicted_class              = POOL_CLASS_CLEAR_WATER;
        tiles_clear[i].probs[POOL_CLASS_CLEAR_WATER] = 0.95f;
        tiles_clear[i].is_hazard                    = false;
    }

    pool_tile_result_t tiles_snow[4];
    memcpy(tiles_snow, tiles_clear, sizeof(tiles_snow));
    tiles_snow[2].predicted_class       = POOL_CLASS_SNOW;
    tiles_snow[2].probs[POOL_CLASS_SNOW] = 0.90f;
    tiles_snow[2].is_hazard             = true;

    pool_frame_summary_t sum_clear;
    pool_frame_summary_t sum_snow;
    pool_aggregate_tiles(tiles_clear, 4, &cfg, &sum_clear);
    pool_aggregate_tiles(tiles_snow, 4, &cfg, &sum_snow);

    assert(!sum_clear.hazard_detected);
    assert(sum_clear.dominant_class == POOL_CLASS_CLEAR_WATER);
    assert(sum_snow.hazard_detected);
    assert(sum_snow.dominant_class == POOL_CLASS_SNOW);
    assert(fabs(sum_snow.coverage_pct - 25.0) < 1e-6);

    pool_debounce_state_t db;
    pool_debounce_init(&db);

    /* Two transient hazard frames must NOT trigger alert */
    assert(!pool_debounce_update(&db, &sum_snow, &cfg));
    assert(!pool_debounce_update(&db, &sum_snow, &cfg));
    assert(!db.alert_active);

    /* A clear frame resets hazard streak */
    assert(!pool_debounce_update(&db, &sum_clear, &cfg));
    assert(db.consecutive_hazard == 0);

    /* Three consecutive hazard frames trigger alert */
    assert(!pool_debounce_update(&db, &sum_snow, &cfg));
    assert(!pool_debounce_update(&db, &sum_snow, &cfg));
    assert(pool_debounce_update(&db, &sum_snow, &cfg));
    assert(db.alert_active);

    /* Four clear frames are not enough to clear; 5th clears */
    for (int i = 0; i < 4; i++) {
        assert(!pool_debounce_update(&db, &sum_clear, &cfg));
        assert(db.alert_active);
    }
    assert(pool_debounce_update(&db, &sum_clear, &cfg));
    assert(!db.alert_active);
}

static void test_parse_model_meta_file(void) {
    const char* tmp_path = "/tmp/test_pool_model_meta.txt";
    FILE* fp             = fopen(tmp_path, "w");
    assert(fp != NULL);
    fprintf(fp, "scale=0.00390625\nzero_point=-128\nis_int8=1\n");
    fclose(fp);

    pool_model_quant_t q;
    assert(pool_parse_model_meta_file(tmp_path, &q));
    assert(fabsf(q.scale - 0.00390625f) < 1e-7f);
    assert(q.zero_point == -128);
    assert(q.is_int8);
    remove(tmp_path);

    assert(!pool_parse_model_meta_file("/tmp/nonexistent_meta_12345.txt", &q));
    assert(!q.is_int8);
    assert(q.zero_point == 0);
}

int main(void) {
    test_config_defaults_and_clamping();
    test_compute_tile_crops_even_and_bounded();
    test_decode_uint8_and_int8_tensors();
    test_aggregate_and_debounce_hysteresis();
    test_parse_model_meta_file();
    printf("ALL C UNIT TESTS PASSED\n");
    return 0;
}
