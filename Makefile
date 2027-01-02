CXX      ?= g++
PYTHON   ?= python3
ORT_DIR  ?= /opt/onnxruntime

LAYER_SO     := plugin/bin/libally_fg_vk.so
LAYER_JSON   := plugin/bin/VkLayer_ALLYFG_frame_generation.json
DAEMON_BIN   := plugin/bin/ally-fg-npud
SPV_HDR      := layer/dualpyr_4tap_spv.hpp
SR_SPV_HDR   := layer/sr_upscale_spv.hpp
DOWN_SPV_HDR := layer/downscale_box_spv.hpp

.PHONY: all shaders layer daemon zip test clean

all: layer daemon

shaders: $(SPV_HDR) $(SR_SPV_HDR) $(DOWN_SPV_HDR)

$(SPV_HDR): shaders/dualpyr_4tap.comp tools/gen_spv_header.py
	$(PYTHON) tools/gen_spv_header.py shaders/dualpyr_4tap.comp $(SPV_HDR)

$(SR_SPV_HDR): shaders/sr_upscale.comp tools/gen_spv_header.py
	$(PYTHON) tools/gen_spv_header.py shaders/sr_upscale.comp $(SR_SPV_HDR) kSrUpscale

$(DOWN_SPV_HDR): shaders/downscale_box.comp tools/gen_spv_header.py
	$(PYTHON) tools/gen_spv_header.py --rgba8-only shaders/downscale_box.comp $(DOWN_SPV_HDR) kDownscaleBox

$(LAYER_JSON): layer/VkLayer_ALLYFG_frame_generation.json
	@mkdir -p $(dir $@)
	cp $< $@

layer: $(LAYER_SO) $(LAYER_JSON)

$(LAYER_SO): layer/ally_fg_vk.cpp layer/ally_fg_vk.map $(SPV_HDR) $(SR_SPV_HDR) $(DOWN_SPV_HDR) common/config.hpp common/ipc.hpp
	@mkdir -p $(dir $@)
	$(CXX) -O2 -std=c++17 -pthread -shared -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
		-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL \
		-Wl,--version-script=layer/ally_fg_vk.map \
		-Ithird_party/include \
		layer/ally_fg_vk.cpp -o $@ -lm

daemon: $(DAEMON_BIN)

$(DAEMON_BIN): daemon/ally_fg_npud.cpp common/ipc.hpp
	@mkdir -p $(dir $@)
	$(CXX) -O3 -march=x86-64-v3 -std=c++17 \
		-I"$(ORT_DIR)/include" \
		daemon/ally_fg_npud.cpp -o $@ \
		-L"$(ORT_DIR)/lib" -lonnxruntime -lpthread \
		-Wl,--disable-new-dtags -Wl,-rpath,'$$ORIGIN/../runtime/lib'

zip: all
	$(PYTHON) tools/build_zip.py

test:
	$(PYTHON) -m py_compile plugin/main.py plugin/tools/cdp_compile.py tools/build_zip.py tools/gen_spv_header.py
	bash -n tools/enable-steamos-npu.sh plugin/install.sh
	@if command -v node >/dev/null 2>&1; then node --check plugin/dist/index.js; fi
	$(PYTHON) -m unittest discover -s tests -v
	@if [ -f "$(LAYER_SO)" ]; then \
		mkdir -p build && \
		$(CXX) -O2 -Wall -Wextra -std=c++17 -pthread -Ithird_party/include tests/test_vk_layer.cpp -o build/test_vk_layer -ldl && \
		./build/test_vk_layer "$(LAYER_SO)"; \
	fi

clean:
	rm -rf build dist $(LAYER_SO) $(DAEMON_BIN) plugin/__pycache__ tests/__pycache__
