cd $HOME
cd ./PolUQBench

source ../anaconda3/bin/activate
conda activate esm

seed=2025

script="la_.py"

for script in "mcd.py";
do
    for label_name in "Adsorption" "Tg" "Rg" "FFV" "Tc" "Density";
    do
        for PLM_name in "PolyNC" "PolyBERT";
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