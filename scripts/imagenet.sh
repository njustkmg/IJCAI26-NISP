testset=('I') # 'I' 'A' 'V' 'R' 'K'
gpu=0 
# # ZS-CLIP
# method=('zs_clip_configs.py')
# # SoTTA
# methods=('sotta_configs.py')
# # TDA
# methods=('tda_configs.py')
# # Tent
# method=('tent_configs.py')
# # TPT
# methods=('tpt_configs.py')
# # AdaND
# method=('zs_noisytta_configs.py')
# #! zs_NISP
method=('zs_NISP_configs.py')
des='DE' #4-1-Mean-LC
OODs=('iNaturalist'  'SUN'  'Places' 'Texture') # 'iNaturalist'  'SUN'  'Places' 'Texture'
w_id=1 
w_oods=(0.3)
N_C1s=(6)
# 10
CUDA_DEVICES=2 #0 2 5 4
lcns=(5)
hidn=(128)
optim_lr=(0.005)
gpu=0
update_batch=(530)

for lcn in "${lcns[@]}"; do
    for OOD in "${OODs[@]}"; do
        for w_ood in "${w_oods[@]}"; do
            for N_C1 in "${N_C1s[@]}"; do
                echo "Running experiment: ID=${testset}, OOD=${OOD}, w_ood=${w_ood}, N_C1=${N_C1}"
                CUDA_VISIBLE_DEVICES=$CUDA_DEVICES python ./main.py \
                    --config configs/$method \
                    --test_set $testset \
                    --OOD_set $OOD \
                    --gpu $gpu \
                    --w_id $w_id \
                    --w_ood $w_ood \
                    --lcn $lcn \
                    --hidn $hidn \
                    --optim_lr $optim_lr \
                    --N_C1 $N_C1 \
                    --N_C2 $N_C1 \
                    --describe $des \
                    --update_batch $update_batch
            done
        done
    done
done

