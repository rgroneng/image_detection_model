/**
 * Copyright (C) 2026, rgroneng
 * Based on Axis Communications acap-native-sdk-examples (Apache-2.0)
 */

#include "channel_util.h"
#include "panic.h"

#include <assert.h>
#include <glib-object.h>
#include <gmodule.h>
#include <syslog.h>

#include "vdo-channel.h"
#include "vdo-map.h"

G_DEFINE_AUTOPTR_CLEANUP_FUNC(VdoResolutionSet, g_free);

bool channel_util_choose_stream_resolution(unsigned int channel_id,
                                           VdoResolution req_res,
                                           VdoResolution* chosen_req,
                                           unsigned int rotation,
                                           VdoFormat* chosen_format) {
    g_autoptr(VdoResolutionSet) set     = NULL;
    g_autoptr(VdoChannel) channel       = NULL;
    g_autoptr(GError) error             = NULL;
    g_autoptr(VdoMap) resolution_filter = vdo_map_new();

    assert(chosen_format);
    assert(chosen_req);

    channel = vdo_channel_get(channel_id, &error);
    if (!channel) {
        panic("%s: Failed vdo_channel_get(): %s", __func__, error->message);
    }

    *chosen_req = req_res;
    if (rotation == 90 || rotation == 270) {
        chosen_req->width  = req_res.height;
        chosen_req->height = req_res.width;
    }

    vdo_map_set_uint32(resolution_filter, "format", *chosen_format);
    vdo_map_set_string(resolution_filter, "select", "minmax");

    set = vdo_channel_get_resolutions(channel, resolution_filter, &error);
    if (!set || set->count == 0) {
        g_clear_pointer(&set, g_free);
        g_clear_error(&error);
        if (*chosen_format == VDO_FORMAT_YUV) {
            panic("%s: No VDO resolutions available for YUV", __func__);
        }
        *chosen_format = VDO_FORMAT_YUV;
        vdo_map_set_uint32(resolution_filter, "format", *chosen_format);
        set = vdo_channel_get_resolutions(channel, resolution_filter, &error);
        if (!set || set->count == 0) {
            panic("%s: No VDO resolutions available: %s",
                  __func__,
                  error ? error->message : "empty set");
        }
    }

    if (chosen_req->width > set->resolutions[1].width) {
        chosen_req->width = set->resolutions[1].width;
    }
    if (chosen_req->height > set->resolutions[1].height) {
        chosen_req->height = set->resolutions[1].height;
    }
    if (chosen_req->width < set->resolutions[0].width) {
        chosen_req->width = set->resolutions[0].width;
    }
    if (chosen_req->height < set->resolutions[0].height) {
        chosen_req->height = set->resolutions[0].height;
    }

    chosen_req->width &= ~1u;
    chosen_req->height &= ~1u;

    const char* format_str = "yuv";
    switch (*chosen_format) {
        case VDO_FORMAT_YUV:
            format_str = "yuv";
            break;
        case VDO_FORMAT_PLANAR_RGB:
            format_str = "planar rgb";
            break;
        case VDO_FORMAT_RGB:
            format_str = "rgb interleaved";
            break;
        default:
            panic("%s: Unknown format %u", __func__, *chosen_format);
    }
    syslog(LOG_INFO,
           "%s: Selected VDO stream %ux%u (%s)",
           __func__,
           chosen_req->width,
           chosen_req->height,
           format_str);

    return true;
}

unsigned int channel_util_get_image_rotation(unsigned int channel_id) {
    g_autoptr(VdoChannel) channel = NULL;
    g_autoptr(GError) error       = NULL;

    channel = vdo_channel_get(channel_id, &error);
    if (!channel) {
        panic("%s: Failed vdo_channel_get() for %u: %s", __func__, channel_id, error->message);
    }
    g_autoptr(VdoMap) info = vdo_channel_get_info(channel, &error);
    if (!info) {
        panic("%s: Failed vdo_channel_get_info(): %s", __func__, error->message);
    }
    return vdo_map_get_uint32(info, "rotation", 0);
}

unsigned int channel_util_get_first_input_channel(void) {
    g_autoptr(VdoChannel) channel = NULL;
    g_autoptr(GError) error       = NULL;
    g_autoptr(VdoMap) ch_desc     = vdo_map_new();

    vdo_map_set_uint32(ch_desc, "input", 1);
    channel = vdo_channel_get_ex(ch_desc, &error);
    if (!channel) {
        panic("%s: Failed vdo_channel_get_ex(): %s", __func__, error->message);
    }
    g_autoptr(VdoMap) info = vdo_channel_get_info(channel, &error);
    if (!info) {
        panic("%s: Failed vdo_channel_get_info(): %s", __func__, error->message);
    }
    return vdo_map_get_uint32(info, "id", 1);
}

VdoPair32u channel_util_get_aspect_ratio(unsigned int channel_id) {
    g_autoptr(VdoChannel) channel = NULL;
    g_autoptr(GError) error       = NULL;
    VdoPair32u aspect_ratio_def   = {.w = 0u, .h = 0u};

    channel = vdo_channel_get(channel_id, &error);
    if (!channel) {
        panic("%s: Failed vdo_channel_get(): %s", __func__, error->message);
    }
    g_autoptr(VdoMap) info = vdo_channel_get_info(channel, &error);
    if (!info) {
        panic("%s: Failed vdo_channel_get_info(): %s", __func__, error->message);
    }
    return vdo_map_get_pair32u(info, "aspect_ratio", aspect_ratio_def);
}
