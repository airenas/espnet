cfg?=Makefile.options
-include $(cfg)
##########################################
corpus_dir ?=
work_dir ?= .data/jets
cuda ?= 0,1,2
ngpu ?= 3
nj ?= 8
test_count ?= 100
split_seed ?= 777
f0min ?= 40
f0max ?= 260
inference_model ?= latest.pth
sample_count ?= 5
train_args ?=
##########################################
jets_options = --tts_task gan_tts \
	--train_config conf/tuning/train_jets.yaml \
	--inference_config "" \
	--tts_exp "$(work_dir)/exp/jets" \
	--tts_stats_dir "$(work_dir)/exp/jets_stats" \
	--srctexts "$(work_dir)/data/tr_no_dev/text" \
	--lang lt --token_type phn --cleaner none --g2p none \
	--fmin 0 --fmax null --f0min "$(f0min)" --f0max "$(f0max)" \
	--ngpu "$(ngpu)" --nj "$(nj)" \
	--inference_nj 1 --inference_model "$(inference_model)" \
	--train_args "$(train_args)"
##########################################
info:
	@echo "corpus_dir: $(corpus_dir)"
	@echo "work_dir: $(work_dir)"
	@echo "cuda: $(cuda)"
	@echo "ngpu: $(ngpu)"
	@echo "nj: $(nj)"
	@echo "test_count: $(test_count)"
	@echo "split_seed: $(split_seed)"
	@echo "f0min: $(f0min)"
	@echo "f0max: $(f0max)"
	@echo "inference_model: $(inference_model)"
	@echo "sample_count: $(sample_count)"
	@echo "train_args: $(train_args)"
.PHONY: info
##########################################
prepare/data:
	@test -n "$(corpus_dir)" || { echo "Set corpus_dir to the prepared Lina corpus directory" >&2; exit 1; }
	python3 local/prepare_lina_corpus.py \
		--corpus-dir "$(corpus_dir)" --work-dir "$(work_dir)" \
		--test-count "$(test_count)" --seed "$(split_seed)"
.PHONY: prepare prepare/data
prepare: prepare/data
	work_dir="$(work_dir)" CUDA_VISIBLE_DEVICES="$(cuda)" ./run.sh \
		--stage 2 --stop_stage 6 $(jets_options)
.PHONY: prepare

train:
	work_dir="$(work_dir)" CUDA_VISIBLE_DEVICES="$(cuda)" ./run.sh \
		--stage 7 --stop_stage 7 $(jets_options)
.PHONY: train

decode:
	work_dir="$(work_dir)" CUDA_VISIBLE_DEVICES="$(cuda)" ./run.sh \
		--stage 8 --stop_stage 8 $(jets_options)
.PHONY: decode

sample:
	@set -eu; \
	case "$(sample_count)" in ''|*[!0-9]*) echo "sample_count must be a positive integer" >&2; exit 1 ;; esac; \
	test "$(sample_count)" -gt 0 || { echo "sample_count must be positive" >&2; exit 1; }; \
	text="$(work_dir)/dump/raw/eval1/text"; \
	model="$(work_dir)/exp/jets/$(inference_model)"; \
	test -s "$$text" || { echo "Evaluation text not found: $$text; run make prepare first" >&2; exit 1; }; \
	test -f "$$model" || { echo "Checkpoint not found: $$model" >&2; exit 1; }; \
	model=$$(readlink -f "$$model"); \
	name=$$(basename "$$model" .pth); \
	output="$(work_dir)/exp/jets/samples/$$name-$(sample_count)"; \
	mkdir -p "$$output"; \
	awk -v n="$(sample_count)" 'NR <= n { print $$1 }' "$$text" > "$$output/keys"; \
	. ./path.sh; \
	CUDA_VISIBLE_DEVICES="" python3 -m espnet2.bin.tts_inference \
		--ngpu 0 --train_config "$(work_dir)/exp/jets/config.yaml" \
		--model_file "$$model" --data_path_and_name_and_type "$$text,text,text" \
		--key_file "$$output/keys" --output_dir "$$output"; \
	echo "Samples: $$output/wav"
.PHONY: sample

pack:
	work_dir="$(work_dir)" CUDA_VISIBLE_DEVICES="$(cuda)" ./run.sh \
		--stage 10 --stop_stage 10 --skip_packing false $(jets_options)
.PHONY: pack
clean:
	@echo -n "Are you sure to delete $(work_dir)/...? [y/N] " && read ans && [ $${ans:-N} = y ]
	@echo -n "Are you REALLY sure to delete $(work_dir)/...? [y/N] " && read ans && [ $${ans:-N} = y ]
	rm -rf $(work_dir)
.PHONY: clean
##########################################
.EXPORT_ALL_VARIABLES:

