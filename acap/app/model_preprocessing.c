/**
 * Copyright (C) 2026, rgroneng
 * Based on Axis Communications acap-native-sdk-examples (Apache-2.0)
 */

#include "model_preprocessing.h"
#include "panic.h"

#include <syslog.h>

static larodModel* create_preprocessing_model(model_provider_t* provider, img_info_t* img_info) {
    larodError* error = NULL;
    const char* input_format_str;
    const char* output_format_str;

    switch (img_info->format) {
        case VDO_FORMAT_YUV:
            input_format_str = "nv12";
            break;
        case VDO_FORMAT_RGB:
            input_format_str = "rgb-interleaved";
            break;
        case VDO_FORMAT_PLANAR_RGB:
            input_format_str = "rgb-planar";
            break;
        default:
            panic("%s: Invalid input format %u", __func__, img_info->format);
    }

    switch (provider->img_info->format) {
        case VDO_FORMAT_YUV:
            output_format_str = "nv12";
            break;
        case VDO_FORMAT_RGB:
            output_format_str = "rgb-interleaved";
            break;
        case VDO_FORMAT_PLANAR_RGB:
            output_format_str = "rgb-planar";
            break;
        default:
            panic("%s: Invalid output format %u", __func__, provider->img_info->format);
    }

    syslog(LOG_INFO,
           "Configuring Larod cpu-proc preprocessing: %ux%u %s -> %ux%u %s (dynamic ROI crop)",
           img_info->width,
           img_info->height,
           input_format_str,
           provider->img_info->width,
           provider->img_info->height,
           output_format_str);

    larodMap* map = larodCreateMap(&error);
    if (!map) {
        panic("%s: Could not create preprocessing larodMap: %s", __func__, error->msg);
    }
    if (!larodMapSetStr(map, "image.input.format", input_format_str, &error) ||
        !larodMapSetIntArr2(map, "image.input.size", img_info->width, img_info->height, &error) ||
        !larodMapSetInt(map, "image.input.row-pitch", img_info->pitch, &error) ||
        !larodMapSetStr(map, "image.output.format", output_format_str, &error) ||
        !larodMapSetInt(map, "image.output.row-pitch", provider->img_info->pitch, &error) ||
        !larodMapSetIntArr2(map,
                            "image.output.size",
                            provider->img_info->width,
                            provider->img_info->height,
                            &error)) {
        panic("%s: Failed setting preprocessing parameters: %s", __func__, error->msg);
    }

    const larodDevice* pp_device = larodGetDevice(provider->conn, "cpu-proc", 0, &error);
    if (!pp_device) {
        panic("%s: Failed getting cpu-proc device: %s", __func__, error->msg);
    }

    larodModel* model =
        larodLoadModel(provider->conn, -1, pp_device, LAROD_ACCESS_PRIVATE, "", map, &error);
    if (!model) {
        panic("%s: Unable to load cpu-proc preprocessing model: %s", __func__, error->msg);
    }

    larodDestroyMap(&map);
    return model;
}

bool model_preprocessing_setup(model_provider_t* provider, img_info_t* img_info) {
    larodError* error  = NULL;
    provider->pp_model = create_preprocessing_model(provider, img_info);

    provider->pp_output_tensors =
        larodAllocModelOutputs(provider->conn,
                               provider->pp_model,
                               LAROD_FD_PROP_READWRITE | LAROD_FD_PROP_MAP,
                               &provider->pp_num_outputs,
                               NULL,
                               &error);
    if (!provider->pp_output_tensors) {
        panic("%s: Failed allocating pp output tensors: %s", __func__, error->msg);
    }
    if (provider->pp_num_outputs != 1) {
        panic("%s: Expected 1 pp output tensor, got %zu", __func__, provider->pp_num_outputs);
    }

    const larodTensorDims* output_dims = larodGetTensorDims(provider->pp_output_tensors[0], &error);
    if (!output_dims || output_dims->len != 4) {
        panic("%s: Invalid pp output dims: %s", __func__, error ? error->msg : "dim len != 4");
    }

    size_t rgb_buffer_size = 0;
    size_t expected_size   = 3 * (size_t)provider->img_info->width * provider->img_info->height;
    if (!larodGetTensorByteSize(provider->pp_output_tensors[0], &rgb_buffer_size, &error)) {
        panic("%s: Could not query pp output byte size: %s", __func__, error->msg);
    }
    if (expected_size != rgb_buffer_size) {
        panic("%s: Expected pp output size %zu, actual %zu",
              __func__,
              expected_size,
              rgb_buffer_size);
    }

    return true;
}
