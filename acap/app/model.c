/**
 * Copyright (C) 2026, rgroneng
 * Based on Axis Communications acap-native-sdk-examples (Apache-2.0)
 */

#include "model.h"
#include "model_preprocessing.h"
#include "panic.h"

#include <errno.h>
#include <fcntl.h>
#include <glib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <syslog.h>
#include <unistd.h>

#define MAX_NBR_POWER_RETRIES 50
#define ACAP_PKG_DIR "/usr/local/packages/pool_snow_ice"

static int open_model_file(const char* model_file) {
    int fd = open(model_file, O_RDONLY);
    if (fd >= 0) {
        return fd;
    }
    if (errno == ENOENT && model_file[0] != '/') {
        gchar* pkg_path = g_build_filename(ACAP_PKG_DIR, model_file, NULL);
        fd              = open(pkg_path, O_RDONLY);
        g_free(pkg_path);
        if (fd >= 0) {
            return fd;
        }
    }
    return -1;
}

bool model_get_tensor_output_info(model_provider_t* provider,
                                  unsigned int tensor_output_index,
                                  model_tensor_output_t* tensor_output) {
    if (!provider || !tensor_output || tensor_output_index >= provider->num_outputs) {
        return false;
    }
    *tensor_output = provider->model_output_tensors[tensor_output_index];
    return true;
}

static void model_job_handle_no_power(int* nbr_of_retries) {
    if (*nbr_of_retries >= MAX_NBR_POWER_RETRIES) {
        panic("%s: Still no power available after %d retries", __func__, *nbr_of_retries);
    }
    syslog(LOG_INFO, "Larod power unavailable, retrying (%d)", *nbr_of_retries);
    *nbr_of_retries = *nbr_of_retries + 1;
    usleep((useconds_t)(250 * 1000 * (*nbr_of_retries)));
}

static int setup_tracked_tensors(model_provider_t* provider, VdoBuffer* vdo_buf) {
    larodError* error = NULL;
    if (provider->num_tracked_tensors >= MAX_NBR_IMG_PROVIDER_BUFFERS) {
        panic("%s: Exceeded MAX_NBR_IMG_PROVIDER_BUFFERS (%d)",
              __func__,
              MAX_NBR_IMG_PROVIDER_BUFFERS);
    }

    int tracked_id               = (int)provider->num_tracked_tensors;
    int64_t vdo_buf_offset       = vdo_buffer_get_offset(vdo_buf);
    int vdo_buf_fd               = vdo_buffer_get_fd(vdo_buf);
    int buf_fd                   = vdo_buf_fd;
    larodTensor** tracked_tensor = provider->img_input_tensors[tracked_id];

    if (!provider->img_info->dmabuf) {
        buf_fd = larodConvertVmemFdToDmabuf(vdo_buf_fd, vdo_buf_offset, &error);
        if (buf_fd == LAROD_INVALID_FD) {
            panic("%s: Failed larodConvertVmemFdToDmabuf(): %s", __func__, error->msg);
        }
        vdo_buf_offset = 0;
    }

    int duped_fd = dup(buf_fd);
    if (duped_fd < 0) {
        panic("%s: Failed to dup fd: %s", __func__, strerror(errno));
    }
    if (!larodSetTensorFd(tracked_tensor[0], duped_fd, &error)) {
        panic("%s: Failed to set tensor fd: %s", __func__, error->msg);
    }
    if (!larodSetTensorFdOffset(tracked_tensor[0], vdo_buf_offset, &error)) {
        panic("%s: Failed to set tensor offset: %s", __func__, error->msg);
    }
    size_t vdo_buf_capacity = vdo_buffer_get_capacity(vdo_buf);
    if (!larodSetTensorFdSize(tracked_tensor[0], vdo_buf_capacity, &error)) {
        panic("%s: Failed to set tensor size: %s", __func__, error->msg);
    }
    if (!larodTrackTensor(provider->conn, tracked_tensor[0], &error)) {
        panic("%s: Failed to track tensor: %s", __func__, error->msg);
    }

    provider->img_duped_fds[tracked_id]       = duped_fd;
    provider->img_tracked_tensors[tracked_id] = vdo_buf_fd;
    provider->num_tracked_tensors++;
    return tracked_id;
}

bool model_run_tile_inference(model_provider_t* provider,
                              VdoBuffer* vdo_buf,
                              const pool_crop_rect_t* crop) {
    if (!provider || !vdo_buf || !crop) {
        return false;
    }

    larodError* error            = NULL;
    static int nbr_power_retries = 0;
    int tracked_id               = -1;

    int vdo_buf_fd = vdo_buffer_get_fd(vdo_buf);
    if (vdo_buf_fd < 0) {
        panic("%s: vdo_buffer_get_fd returned negative fd", __func__);
    }
    for (size_t i = 0; i < provider->num_tracked_tensors; i++) {
        if (provider->img_tracked_tensors[i] == vdo_buf_fd) {
            tracked_id = (int)i;
            break;
        }
    }
    if (tracked_id == -1) {
        tracked_id = setup_tracked_tensors(provider, vdo_buf);
    }

    larodTensor** input_tensors = provider->img_input_tensors[tracked_id];

    if (!larodMapSetIntArr4(provider->crop_map,
                            "image.input.crop",
                            (int64_t)crop->x,
                            (int64_t)crop->y,
                            (int64_t)crop->w,
                            (int64_t)crop->h,
                            &error)) {
        panic("%s: Failed setting image.input.crop: %s", __func__, error->msg);
    }

    if (!provider->pp_req) {
        provider->pp_req = larodCreateJobRequest(provider->pp_model,
                                                 input_tensors,
                                                 1,
                                                 provider->pp_output_tensors,
                                                 provider->pp_num_outputs,
                                                 provider->crop_map,
                                                 &error);
        if (!provider->pp_req) {
            panic("%s: Failed creating preprocessing job request: %s", __func__, error->msg);
        }
    } else {
        if (!larodSetJobRequestInputs(provider->pp_req, input_tensors, 1, &error)) {
            panic("%s: Failed setting preprocessing job inputs: %s", __func__, error->msg);
        }
        if (!larodSetJobRequestParams(provider->pp_req, provider->crop_map, &error)) {
            panic("%s: Failed updating preprocessing crop params: %s", __func__, error->msg);
        }
    }

    if (!larodRunJob(provider->conn, provider->pp_req, &error)) {
        if (error->code != LAROD_ERROR_POWER_NOT_AVAILABLE) {
            panic("%s: Unable to run preprocessing job: %s (%d)",
                  __func__,
                  error->msg,
                  error->code);
        }
        larodClearError(&error);
        model_job_handle_no_power(&nbr_power_retries);
        return false;
    }

    if (!provider->inf_req) {
        provider->inf_req = larodCreateJobRequest(provider->model,
                                                  provider->pp_output_tensors,
                                                  provider->pp_num_outputs,
                                                  provider->output_tensors,
                                                  provider->num_outputs,
                                                  NULL,
                                                  &error);
        if (!provider->inf_req) {
            panic("%s: Failed creating inference job request: %s", __func__, error->msg);
        }
    }

    if (!larodRunJob(provider->conn, provider->inf_req, &error)) {
        if (error->code != LAROD_ERROR_POWER_NOT_AVAILABLE) {
            panic("%s: Unable to run inference job: %s (%d)", __func__, error->msg, error->code);
        }
        larodClearError(&error);
        model_job_handle_no_power(&nbr_power_retries);
        return false;
    }

    VdoFrame* frame = vdo_buffer_get_frame(vdo_buf);
    uint64_t pts    = vdo_frame_get_timestamp(frame);
    for (size_t i = 0; i < provider->num_outputs; i++) {
        provider->model_output_tensors[i].timestamp = pts;
    }
    nbr_power_retries = 0;
    return true;
}

static void setup_tensors(larodConnection* conn,
                          larodModel* model,
                          larodTensor*** input_tensors,
                          size_t* num_inputs,
                          larodTensor*** output_tensors,
                          size_t* num_outputs) {
    larodError* error = NULL;

    *input_tensors = larodAllocModelInputs(conn, model, 0, num_inputs, NULL, &error);
    if (!*input_tensors) {
        panic("%s: Failed retrieving input tensors: %s", __func__, error->msg);
    }
    *output_tensors = larodAllocModelOutputs(conn,
                                             model,
                                             LAROD_FD_PROP_READWRITE | LAROD_FD_PROP_MAP,
                                             num_outputs,
                                             NULL,
                                             &error);
    if (!*output_tensors) {
        panic("%s: Failed retrieving output tensors: %s", __func__, error->msg);
    }
}

static larodModel* create_inference_model(model_provider_t* provider,
                                          const char* model_file,
                                          const char* device_name) {
    larodError* error = NULL;

    provider->larod_model_fd = open_model_file(model_file);
    if (provider->larod_model_fd < 0) {
        panic("%s: Unable to open model file %s: %s", __func__, model_file, strerror(errno));
    }

    size_t num_devices         = 0;
    const larodDevice** devices = larodListDevices(provider->conn, &num_devices, &error);
    if (!devices || num_devices == 0) {
        panic("%s: Unable to list larod devices: %s", __func__, error ? error->msg : "none");
    }

    bool found_device = false;
    for (size_t i = 0; i < num_devices; i++) {
        const char* dev_str = larodGetDeviceName(devices[i], &error);
        if (g_strcmp0(dev_str, device_name) == 0) {
            found_device = true;
            break;
        }
    }
    if (!found_device) {
        panic("%s: Requested larod device '%s' not found", __func__, device_name);
    }
    provider->device_name = device_name;

    const larodDevice* device = larodGetDevice(provider->conn, device_name, 0, &error);
    if (!device) {
        panic("%s: Failed larodGetDevice(%s): %s", __func__, device_name, error->msg);
    }

    syslog(LOG_INFO, "Loading model %s onto %s (first compile may take up to 90s)", model_file, device_name);
    larodModel* model = larodLoadModel(provider->conn,
                                       provider->larod_model_fd,
                                       device,
                                       LAROD_ACCESS_PRIVATE,
                                       "pool_snow_ice_model",
                                       NULL,
                                       &error);
    uint8_t nbr_power_retries = 1;
    while (!model && error != NULL && error->code == LAROD_ERROR_POWER_NOT_AVAILABLE) {
        larodClearError(&error);
        usleep((useconds_t)(250 * 1000 * nbr_power_retries));
        model = larodLoadModel(provider->conn,
                               provider->larod_model_fd,
                               device,
                               LAROD_ACCESS_PRIVATE,
                               "pool_snow_ice_model",
                               NULL,
                               &error);
        nbr_power_retries++;
        if (nbr_power_retries >= MAX_NBR_POWER_RETRIES) {
            panic("%s: Power unavailable when loading model", __func__);
        }
    }
    if (!model) {
        panic("%s: Unable to load model on %s: %s", __func__, device_name, error->msg);
    }
    syslog(LOG_INFO, "Model loaded successfully on %s", device_name);
    return model;
}

model_provider_t*
model_provider_new(const char* model_file, const char* device_name, size_t* num_output_tensors) {
    model_provider_t* provider = calloc(1, sizeof(model_provider_t));
    if (!provider) {
        panic("%s: Unable to allocate model_provider_t: %s", __func__, strerror(errno));
    }
    provider->larod_model_fd = -1;
    for (size_t i = 0; i < MAX_NBR_IMG_PROVIDER_BUFFERS; i++) {
        provider->img_tracked_tensors[i] = -1;
        provider->img_duped_fds[i]       = -1;
    }

    larodError* error = NULL;
    if (!larodConnect(&provider->conn, &error)) {
        panic("%s: Could not connect to larod: %s", __func__, error->msg);
    }

    larodTensor** input_tensors = NULL;
    size_t num_inputs           = 0;
    provider->model             = create_inference_model(provider, model_file, device_name);
    setup_tensors(provider->conn,
                  provider->model,
                  &input_tensors,
                  &num_inputs,
                  &provider->output_tensors,
                  &provider->num_outputs);

    if (num_inputs != 1) {
        panic("%s: Expected 1 input tensor, got %zu", __func__, num_inputs);
    }

    const larodTensorDims* input_dims = larodGetTensorDims(input_tensors[0], &error);
    if (!input_dims || input_dims->len != 4) {
        panic("%s: Expected 4D NHWC input tensor: %s",
              __func__,
              error ? error->msg : "invalid dims");
    }

    provider->img_info = calloc(1, sizeof(img_info_t));
    if (!provider->img_info) {
        panic("%s: Unable to allocate img_info: %s", __func__, strerror(errno));
    }
    provider->img_info->format = VDO_FORMAT_RGB;
    provider->img_info->height = (unsigned int)input_dims->dims[1];
    provider->img_info->width  = (unsigned int)input_dims->dims[2];

    const larodTensorPitches* input_pitches = larodGetTensorPitches(input_tensors[0], &error);
    if (!input_pitches) {
        panic("%s: Failed retrieving input tensor pitches: %s", __func__, error->msg);
    }
    provider->img_info->pitch = (unsigned int)input_pitches->pitches[2];

    syslog(LOG_INFO,
           "Model input: %ux%u RGB interleaved (pitch=%u)",
           provider->img_info->width,
           provider->img_info->height,
           provider->img_info->pitch);

    provider->model_output_tensors = calloc(provider->num_outputs, sizeof(model_tensor_output_t));
    if (!provider->model_output_tensors) {
        panic("%s: Failed allocating model_output_tensors", __func__);
    }
    for (size_t i = 0; i < provider->num_outputs; i++) {
        int fd = larodGetTensorFd(provider->output_tensors[i], &error);
        if (fd == LAROD_INVALID_FD) {
            panic("%s: Could not get output tensor fd: %s", __func__, error->msg);
        }
        size_t output_size = 0;
        if (!larodGetTensorFdSize(provider->output_tensors[i], &output_size, &error)) {
            panic("%s: Could not get output tensor byte size: %s", __func__, error->msg);
        }
        void* data = mmap(NULL, output_size, PROT_READ, MAP_SHARED, fd, 0);
        if (data == MAP_FAILED) {
            panic("%s: Could not mmap output tensor: %s", __func__, strerror(errno));
        }
        larodTensorDataType datatype = larodGetTensorDataType(provider->output_tensors[i], &error);
        if (datatype == LAROD_TENSOR_DATA_TYPE_INVALID) {
            panic("%s: Could not get output tensor dtype: %s", __func__, error->msg);
        }
        provider->model_output_tensors[i].fd       = fd;
        provider->model_output_tensors[i].size     = output_size;
        provider->model_output_tensors[i].data     = data;
        provider->model_output_tensors[i].datatype = datatype;
    }

    *num_output_tensors = provider->num_outputs;
    larodDestroyTensors(provider->conn, &input_tensors, num_inputs, &error);
    return provider;
}

img_info_t model_provider_get_model_metadata(model_provider_t* provider) {
    return *provider->img_info;
}

bool model_provider_update_image_metadata(model_provider_t* provider, VdoMap* image_map) {
    larodError* error   = NULL;
    img_info_t img_info = {0};

    const char* buffer_type = vdo_map_get_string(image_map, "buffer.type", NULL, "memfd");
    img_info.format         = vdo_map_get_uint32(image_map, "format", 0);
    img_info.width          = vdo_map_get_uint32(image_map, "width", 0);
    img_info.height         = vdo_map_get_uint32(image_map, "height", 0);
    img_info.pitch          = vdo_map_get_uint32(image_map, "pitch", 0);
    img_info.nbr_buffers    = vdo_map_get_uint32(image_map, "buffer.count", 0);
    img_info.dmabuf         = g_strcmp0(buffer_type, "vmem") != 0;

    if (img_info.nbr_buffers > MAX_NBR_IMG_PROVIDER_BUFFERS) {
        panic("%s: buffer.count (%u) > MAX_NBR_IMG_PROVIDER_BUFFERS (%d)",
              __func__,
              img_info.nbr_buffers,
              MAX_NBR_IMG_PROVIDER_BUFFERS);
    }

    // Always enable cpu-proc so dynamic Pool ROI + NxN tile cropping works on every frame
    provider->use_preprocessing     = true;
    provider->img_info->nbr_buffers = img_info.nbr_buffers;
    provider->img_info->dmabuf      = img_info.dmabuf;

    provider->crop_map = larodCreateMap(&error);
    if (!provider->crop_map) {
        panic("%s: Failed creating crop_map: %s", __func__, error->msg);
    }

    larodTensorLayout tensor_layout = LAROD_TENSOR_LAYOUT_UNSPECIFIED;
    if (img_info.format == VDO_FORMAT_RGB) {
        tensor_layout = LAROD_TENSOR_LAYOUT_NHWC;
    } else if (img_info.format == VDO_FORMAT_PLANAR_RGB) {
        tensor_layout = LAROD_TENSOR_LAYOUT_NCHW;
    } else if (img_info.format == VDO_FORMAT_YUV) {
        tensor_layout = LAROD_TENSOR_LAYOUT_420SP;
    }
    if (tensor_layout == LAROD_TENSOR_LAYOUT_UNSPECIFIED) {
        panic("%s: Unsupported VDO format %u", __func__, img_info.format);
    }

    if (!model_preprocessing_setup(provider, &img_info)) {
        panic("%s: Failed setting up preprocessing", __func__);
    }

    for (size_t i = 0; i < img_info.nbr_buffers; i++) {
        larodTensor** input_tensors = larodCreateTensors(1, &error);
        if (!input_tensors) {
            panic("%s: Failed creating input tensor [%zu]: %s", __func__, i, error->msg);
        }
        if (!larodSetTensorDataType(input_tensors[0], LAROD_TENSOR_DATA_TYPE_UINT8, &error) ||
            !larodSetTensorLayout(input_tensors[0], tensor_layout, &error) ||
            !larodBuildTensorDims(input_tensors[0],
                                  tensor_layout,
                                  img_info.width,
                                  img_info.height,
                                  3,
                                  &error) ||
            !larodBuildTensorPitches(input_tensors[0],
                                     tensor_layout,
                                     img_info.pitch,
                                     img_info.height,
                                     3,
                                     &error) ||
            !larodSetTensorFdProps(input_tensors[0],
                                   LAROD_FD_PROP_MAP | LAROD_FD_PROP_DMABUF,
                                   &error)) {
            panic("%s: Failed configuring input tensor [%zu]: %s", __func__, i, error->msg);
        }
        provider->img_input_tensors[i] = input_tensors;
    }

    return true;
}

void model_provider_destroy(model_provider_t* provider) {
    if (!provider) {
        return;
    }
    larodError* error = NULL;

    larodDestroyMap(&provider->crop_map);
    larodDestroyModel(&provider->pp_model);
    larodDestroyModel(&provider->model);

    if (provider->conn) {
        if (provider->img_info) {
            for (size_t i = 0; i < provider->img_info->nbr_buffers; i++) {
                if (provider->img_input_tensors[i]) {
                    larodDestroyTensors(provider->conn, &provider->img_input_tensors[i], 1, &error);
                    larodClearError(&error);
                }
                if (provider->img_duped_fds[i] >= 0) {
                    close(provider->img_duped_fds[i]);
                }
            }
        }
        if (provider->pp_output_tensors) {
            larodDestroyTensors(provider->conn,
                                &provider->pp_output_tensors,
                                provider->pp_num_outputs,
                                &error);
            larodClearError(&error);
        }
        if (provider->output_tensors) {
            larodDestroyTensors(provider->conn,
                                &provider->output_tensors,
                                provider->num_outputs,
                                &error);
            larodClearError(&error);
        }
        larodDisconnect(&provider->conn, NULL);
    }

    if (provider->larod_model_fd >= 0) {
        close(provider->larod_model_fd);
    }
    if (provider->model_output_tensors) {
        for (size_t i = 0; i < provider->num_outputs; i++) {
            if (provider->model_output_tensors[i].data &&
                provider->model_output_tensors[i].data != MAP_FAILED) {
                munmap(provider->model_output_tensors[i].data,
                       provider->model_output_tensors[i].size);
            }
            if (provider->model_output_tensors[i].fd >= 0) {
                close(provider->model_output_tensors[i].fd);
            }
        }
        free(provider->model_output_tensors);
    }
    free(provider->img_info);
    larodDestroyJobRequest(&provider->pp_req);
    larodDestroyJobRequest(&provider->inf_req);
    free(provider);
}
