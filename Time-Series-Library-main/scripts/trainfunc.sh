#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1

train(){
python -u run.py \
  --task_name $1 \
  --is_training 1 \
  --root_path /data/lzh/cam-can264/\
  --data_path CamCan-rest-timeSeries-FC-label.mat\
  --model_id FeatOrder \
  --model FeatOrder \
  --data cam_can \
  --seq_len 256\
  --enc_in 264\
  --e_layers 1 \
  --batch_size 32 \
  --d_model 32 \
  --d_ff 32 \
  --patch_len 4\
  --des 'Exp' \
  --itr 1 \
  --learning_rate 0.00002 \
  --train_epochs 100 \
  --patience 3\
  --label_key $2\
  --num_class 1\
  --fold_i $3\
  --use_multi_gpu
}