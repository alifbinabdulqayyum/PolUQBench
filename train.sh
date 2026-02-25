cd $HOME
cd ./PolUQBench

source ../anaconda3/bin/activate
conda activate esm

seed=2025

# for script in "bnnvi.py" "der.py" "deepensemble.py" "dkl.py";
# for script in "la_.py" "maskensemble.py" "mcd.py" "mfvi.py";
# for script in "mve.py" "qreg.py" "swag.py";
# for script in "vbll_.py" "vbll_sngp.py" "zigzag.py";
# for script in "bnnvi.py";
# for script in "deepensemble.py";
# for script in "der.py" "dkl.py";
# for script in "mfvi.py";
# do
#     for label_name in "Adsorption" "Tg" "Rg" "FFV" "Tc" "Density";
#     do
#         for PLM_name in "PolyNC" "PolyBERT";
#         do
#             for valid_split_idx in 0 1 2 3 4;
#             do
#                 python $script \
#                     --seed $seed \
#                     --PLM-name $PLM_name \
#                     --label-name $label_name \
#                     --valid-split-idx $valid_split_idx \
#                     --max-epochs 100 \
#                     --split-ood &
#             done
#         done
#         wait
#     done
# done

for script in "mcd.py";
do
    for label_name in "Density"; #"Adsorption" "Tg" "Rg" "FFV" "Tc" "Density";
    do
        for PLM_name in "PolyBERT"; #"PolyNC" "PolyBERT";
        do
            for valid_split_idx in 0 1 2 3 4;
            do
                python $script \
                    --seed $seed \
                    --PLM-name $PLM_name \
                    --label-name $label_name \
                    --valid-split-idx $valid_split_idx \
                    --max-epochs 100 \
                    --split-ood #&
            done
        done
        # wait
    done
done