/**
 * Copyright (C) 2026, rgroneng
 * Licensed under the Apache License, Version 2.0
 */

#pragma once

__attribute__((noreturn)) __attribute__((format(printf, 1, 2))) void panic(const char* format, ...);
