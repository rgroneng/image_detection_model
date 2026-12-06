/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#pragma once

#include "pool_logic.h"

typedef struct param_config_ctx param_config_ctx_t;

param_config_ctx_t* param_config_new(pool_config_t* target_cfg);
void param_config_destroy(param_config_ctx_t* ctx);
