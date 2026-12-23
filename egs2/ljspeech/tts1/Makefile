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

pack:
	work_dir="$(work_dir)" CUDA_VISIBLE_DEVICES="$(cuda)" ./run.sh \
		--stage 10 --stop_stage 10 --skip_packing false $(jets_options)
.PHONY: pack
##########################################
.EXPORT_ALL_VARIABLES:

