# SPDX-License-Identifier: Apache-2.0

zephyr_include_directories(.)

add_subdirectory_ifdef(CONFIG_GCP_CJSON ./cjson)
