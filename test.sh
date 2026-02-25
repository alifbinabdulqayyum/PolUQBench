cd $HOME
cd ./PolUQBench

source ../anaconda3/bin/activate
conda activate esm

seed=730007773
# seed=2025

# for script in "zigzag_test.py" "vbll_test.py" "vbll_sngp_test.py" "qreg_test.py" "mve_test.py";
# for script in "mfvi_test.py" "maskensemble_test.py" "dkl_test.py" "der_test.py" "deepensemble_test.py";
# for script in "swag_test.py" "la_test.py" "mcd_test.py" "bnnvi_test.py";
# for script in "bnnvi_test.py" "mcd_test.py"; # "la_test.py" "swag_test.py";
for script in "la_test.py";
do
    for label_name in "Adsorption" "Tg" "Rg" "FFV" "Tc" "Density";
    do
        for PLM_name in "PolyNC" "PolyBERT"; #"PolyNC" "PolyBERT";
        do
            for valid_split_idx in 0 1 2 3 4;
            do
                python $script \
                    --seed $seed \
                    --PLM-name $PLM_name \
                    --label-name $label_name \
                    --valid-split-idx $valid_split_idx & #\
                    # --split-ood &
            done
        done
        wait
    done
done


echo "DONE" 