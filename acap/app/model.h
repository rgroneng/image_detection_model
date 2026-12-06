/**
 * Copyright (C) 2026, rgroneng
 * Based on Axis Communications acap-native-sdk-examples (Apache-2.0)
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "larod.h"
#include "pool_logic.h"
#include "vdo-buffer.h"
#include "vdo-frame.h"
#include "vdo-types.h"

#define MAX_NBR_IMG_PROVIDER_BUFFERS 5

typedef struct img_info {
    VdoFormat format;
    unsigned int width;
    unsigned int height;
    unsigned int pitch;
    unsigned int nbr_buffers;
    bool dmabuf;
} img_info_t;

typedef struct model_tensor_output {
    int fd;
    void* data;
    size_t size;
    larodTensorDataType datatype;
    uint64_t timestamp;
} model_tensor_output_t;

typedef struct model_provider {
    larodConnection* conn;
    const char* device_name;

    larodTensor** output_tensors;
    size_t num_outputs;
    larodJobRequest* inf_req;
    larodModel* model;
    model_tensor_output_t* model_output_tensors;
    int larod_model_fd;

    bool use_preprocessing;
    larodTensor** pp_output_tensors;
    size_t pp_num_outputs;
    larodMap* crop_map;
    larodJobRequest* pp_req;
    larodModel* pp_model;

    img_info_t* img_info;
    larodTensor** img_input_tensors[MAX_NBR_IMG_PROVIDER_BUFFERS];
    int img_tracked_tensors[MAX_NBR_IMG_PROVIDER_BUFFERS];
    int img_duped_fds[MAX_NBR_IMG_PROVIDER_BUFFERS];
    size_t num_tracked_tensors;
} model_provider_t;

model_provider_t*
model_provider_new(const char* model_file, const char* device_name, size_t* num_output_tensors);

void model_provider_destroy(model_provider_t* provider);

img_info_t model_provider_get_model_metadata(model_provider_t* provider);

bool model_provider_update_image_metadata(model_provider_t* provider, VdoMap* image_map);

bool model_run_tile_inference(model_provider_t* provider,
                              VdoBuffer* vdo_buf,
                              const pool_crop_rect_t* crop);

bool model_get_tensor_output_info(model_provider_t* provider,
                                  unsigned int tensor_output_index,
                                  model_tensor_output_t* tensor_output);
