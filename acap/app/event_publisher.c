/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#include "event_publisher.h"

#include <axsdk/axevent.h>
#include <glib.h>
#include <stdlib.h>
#include <syslog.h>

struct event_publisher {
    AXEventHandler* handler;
    guint alert_decl_id;
    guint status_decl_id;
    bool alert_declared;
    bool status_declared;
    bool pending_alert;
    bool has_pending_alert;
};

static void send_alert_internal(event_publisher_t* pub, bool active) {
    AXEventKeyValueSet* kvs = ax_event_key_value_set_new();
    GError* error           = NULL;
    gboolean active_val     = active ? TRUE : FALSE;

    if (!ax_event_key_value_set_add_key_value(
            kvs, "active", NULL, &active_val, AX_VALUE_TYPE_BOOL, &error)) {
        syslog(LOG_WARNING, "Failed setting alert key value: %s", error->message);
        g_clear_error(&error);
        ax_event_key_value_set_free(kvs);
        return;
    }

    AXEvent* event = ax_event_new2(kvs, NULL);
    ax_event_key_value_set_free(kvs);
    if (!event) {
        syslog(LOG_WARNING, "Failed creating alert AXEvent");
        return;
    }

    if (!ax_event_handler_send_event(pub->handler, pub->alert_decl_id, event, &error)) {
        syslog(LOG_WARNING, "Failed sending alert AXEvent: %s", error->message);
        g_clear_error(&error);
    } else {
        syslog(LOG_INFO, "Published AXEvent SnowOrIceDetected: active=%s", active ? "true" : "false");
    }
    ax_event_free(event);
}

static void on_alert_declared(guint declaration, gpointer user_data) {
    event_publisher_t* pub = (event_publisher_t*)user_data;
    pub->alert_declared    = true;
    syslog(LOG_INFO, "AXEvent SnowOrIceDetected declared (id=%u)", declaration);
    if (pub->has_pending_alert) {
        send_alert_internal(pub, pub->pending_alert);
        pub->has_pending_alert = false;
    }
}

static void on_status_declared(guint declaration, gpointer user_data) {
    event_publisher_t* pub = (event_publisher_t*)user_data;
    pub->status_declared   = true;
    syslog(LOG_INFO, "AXEvent PoolSurfaceStatus declared (id=%u)", declaration);
}

static void declare_alert_event(event_publisher_t* pub) {
    AXEventKeyValueSet* kvs = ax_event_key_value_set_new();
    GError* error           = NULL;
    gboolean init_active    = FALSE;

    ax_event_key_value_set_add_key_value(
        kvs, "topic0", "tnsaxis", "CameraApplicationPlatform", AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "topic1", "tnsaxis", "PoolSnowIceDetector", AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "topic2", "tnsaxis", "SnowOrIceDetected", AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "active", NULL, &init_active, AX_VALUE_TYPE_BOOL, NULL);

    ax_event_key_value_set_mark_as_data(kvs, "active", NULL, NULL);
    ax_event_key_value_set_add_nice_names(
        kvs, "topic1", "tnsaxis", NULL, "Pool Snow & Ice Detector", NULL);
    ax_event_key_value_set_add_nice_names(
        kvs, "topic2", "tnsaxis", NULL, "Snow or Ice Detected", NULL);
    ax_event_key_value_set_add_nice_names(
        kvs, "active", NULL, "Snow or Ice Active", NULL, NULL);

    if (!ax_event_handler_declare(pub->handler,
                                  kvs,
                                  FALSE,
                                  &pub->alert_decl_id,
                                  on_alert_declared,
                                  pub,
                                  &error)) {
        syslog(LOG_WARNING, "Failed declaring SnowOrIceDetected event: %s", error->message);
        g_clear_error(&error);
    }

    ax_event_key_value_set_free(kvs);
}

static void declare_status_event(event_publisher_t* pub) {
    AXEventKeyValueSet* kvs = ax_event_key_value_set_new();
    GError* error           = NULL;
    const gchar* init_surf  = "clear_water";
    gdouble init_cov        = 0.0;
    gdouble init_conf       = 0.0;

    ax_event_key_value_set_add_key_value(
        kvs, "topic0", "tnsaxis", "CameraApplicationPlatform", AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "topic1", "tnsaxis", "PoolSnowIceDetector", AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "topic2", "tnsaxis", "PoolSurfaceStatus", AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "surface", NULL, init_surf, AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "coverage", NULL, &init_cov, AX_VALUE_TYPE_DOUBLE, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "confidence", NULL, &init_conf, AX_VALUE_TYPE_DOUBLE, NULL);

    ax_event_key_value_set_mark_as_data(kvs, "surface", NULL, NULL);
    ax_event_key_value_set_mark_as_data(kvs, "coverage", NULL, NULL);
    ax_event_key_value_set_mark_as_data(kvs, "confidence", NULL, NULL);
    ax_event_key_value_set_add_nice_names(
        kvs, "topic1", "tnsaxis", NULL, "Pool Snow & Ice Detector", NULL);
    ax_event_key_value_set_add_nice_names(
        kvs, "topic2", "tnsaxis", NULL, "Pool Surface Status", NULL);

    if (!ax_event_handler_declare(pub->handler,
                                  kvs,
                                  FALSE,
                                  &pub->status_decl_id,
                                  on_status_declared,
                                  pub,
                                  &error)) {
        syslog(LOG_WARNING, "Failed declaring PoolSurfaceStatus event: %s", error->message);
        g_clear_error(&error);
    }

    ax_event_key_value_set_free(kvs);
}

event_publisher_t* event_publisher_new(void) {
    event_publisher_t* pub = calloc(1, sizeof(event_publisher_t));
    if (!pub) {
        return NULL;
    }
    pub->handler = ax_event_handler_new();
    if (!pub->handler) {
        free(pub);
        return NULL;
    }
    declare_alert_event(pub);
    declare_status_event(pub);
    return pub;
}

void event_publisher_destroy(event_publisher_t* pub) {
    if (!pub) {
        return;
    }
    if (pub->handler) {
        if (pub->alert_decl_id != 0) {
            ax_event_handler_undeclare(pub->handler, pub->alert_decl_id, NULL);
        }
        if (pub->status_decl_id != 0) {
            ax_event_handler_undeclare(pub->handler, pub->status_decl_id, NULL);
        }
        ax_event_handler_free(pub->handler);
    }
    free(pub);
}

void event_publisher_send_alert(event_publisher_t* pub, bool active) {
    if (!pub || !pub->handler) {
        return;
    }
    if (!pub->alert_declared) {
        pub->pending_alert     = active;
        pub->has_pending_alert = true;
        return;
    }
    send_alert_internal(pub, active);
}

void event_publisher_send_status(event_publisher_t* pub,
                                 const char* surface,
                                 double coverage_pct,
                                 double confidence) {
    if (!pub || !pub->handler || !pub->status_declared || !surface) {
        return;
    }

    AXEventKeyValueSet* kvs = ax_event_key_value_set_new();
    GError* error           = NULL;
    gdouble cov_val         = coverage_pct;
    gdouble conf_val        = confidence;

    ax_event_key_value_set_add_key_value(
        kvs, "surface", NULL, surface, AX_VALUE_TYPE_STRING, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "coverage", NULL, &cov_val, AX_VALUE_TYPE_DOUBLE, NULL);
    ax_event_key_value_set_add_key_value(
        kvs, "confidence", NULL, &conf_val, AX_VALUE_TYPE_DOUBLE, NULL);

    AXEvent* event = ax_event_new2(kvs, NULL);
    ax_event_key_value_set_free(kvs);
    if (!event) {
        syslog(LOG_WARNING, "Failed creating status AXEvent");
        return;
    }

    if (!ax_event_handler_send_event(pub->handler, pub->status_decl_id, event, &error)) {
        syslog(LOG_WARNING, "Failed sending status AXEvent: %s", error->message);
        g_clear_error(&error);
    }
    ax_event_free(event);
}
