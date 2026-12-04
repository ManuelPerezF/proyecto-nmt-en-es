SEED = 23

PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

MIN_FREQ = 2          
MAX_TRAIN_LEN = 128
MAX_SEQ_LEN = 256       
MAX_DECODE_LEN = 200

BATCH_SIZE = 64


EXPECTED_TEST_HASH = "dbac04ac5648"

MODEL_CONFIGS = {
    "A_bilstm_attn": dict(
        emb_dim=256, hid_dim=512, dropout=0.3,
        lr=1e-3, warmup_steps=0, epochs=20, patience=4,
        teacher_forcing_ratio=1.0, clip=1.0,
    ),
    "B_transformer_compacto": dict(
        d_model=128, num_heads=4, d_ff=512, num_layers=2, dropout=0.1,
        lr=5e-4, warmup_steps=1000, epochs=30, patience=5, clip=1.0,
    ),
    "C_transformer_base": dict(
        d_model=512, num_heads=8, d_ff=2048, num_layers=6, dropout=0.1,
        lr=1e-4, warmup_steps=1000, epochs=25, patience=5, clip=1.0,
    ),
}

PRETRAINED_NAME = "Helsinki-NLP/opus-mt-en-es"

D_CONFIGS = {
    "D1_full_lr5e-5_wd0.01": dict(
        lr=5e-5, weight_decay=0.01, warmup_ratio=0.1,
        freeze_encoder=False, freeze_embeddings=False,
        epochs=4, patience=2, batch_size=32, clip=1.0,
    ),
    "D2_frozen_enc_lr1e-4": dict(
        lr=1e-4, weight_decay=0.0, warmup_ratio=0.1,
        freeze_encoder=True, freeze_embeddings=True,
        epochs=4, patience=2, batch_size=32, clip=1.0,
    ),
}

USE_AMP = True  
