/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#pragma once

#include <stdbool.h>

typedef struct event_publisher event_publisher_t;

event_publisher_t* event_publisher_new(void);
void event_publisher_destroy(event_publisher_t* pub);

void event_publisher_send_alert(event_publisher_t* pub, bool active);
void event_publisher_send_status(event_publisher_t* pub,
                                 const char* surface,
                                 double coverage_pct,
                                 double confidence);
