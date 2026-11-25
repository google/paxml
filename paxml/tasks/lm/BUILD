# coding=utf-8
# Copyright 2022 The Pax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Description:
#   Language modeling-specific libraries and model configurations

load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("//praxis:build-visibility.bzl", "JAX_VISIBILITY")

package(default_visibility = JAX_VISIBILITY)

licenses(["notice"])

py_library(
    name = "input_generator",
    srcs = ["input_generator.py"],
    type_checking = True,
    deps = [
        # Implicit absl.logging dependency.
        # Implicit jax dependency.
        "//praxis:base_input",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_library(
    name = "model_params",
    srcs = ["model_params.py"],
    type_checking = True,
    deps = [
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//paxml:base_experiment",
        "//paxml:tasks_lib",
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:base_model",
        "//praxis:optimizers",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:schedules",
        "//praxis/layers",
        "//praxis/layers:activations",
        "//praxis/layers:embedding_softmax",
        "//praxis/layers:gpu_fast_attention",
        "//praxis/layers:models",
        "//praxis/layers:transformer_models",
        "//praxis/layers/injection:fp8_nvidia_gpu",
    ],
)

filegroup(
    name = "testdata",
    testonly = 1,
    srcs = glob(["testdata/*"]),
)

py_test(
    name = "input_generator_test",
    srcs = ["input_generator_test.py"],
    data = [":testdata"],
    type_checking = True,
    deps = [
        ":input_generator",
        # Implicit absl.testing.absltest.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit numpy dependency.
        "//paxml:test_helper",
        "//praxis:base_hyperparams",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)
