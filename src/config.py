"""Settings and file locations."""
import os
from pathlib import Path

SEEDS = [0]
N_FOLDS = 5
BAG_SEEDS = 3
FOREST_WEIGHT = 0.1
USD_TO_GEL = 3.246375
DATA = Path(os.environ.get('DATA_DIR', 'data'))
RAW_TRAIN = DATA / 'train.json'
RAW_TEST = DATA / 'test.json'
PLACES_FILE = DATA / 'places.csv'  # optional
SAMPLE_FILE = DATA / 'sample_submission.csv'  # optional
OUT = Path(os.environ.get('OUTPUT_DIR', 'outputs'))

CENTRE = (41.6947, 44.8002)
TAG_MIN_SHARE = 0.0  # keep all tag types present in training
CONF = 0.6

PARAM_SYNONYMS = {1194: 1151, 1213: 1151, 1212: 1149, 1216: 1148, 1219: 1150,
                  1221: 1153, 1224: 1147, 1230: 1157, 1199: 1144}
ZERO_MISSING = ['total_square', 'rooms', 'toilet', 'floor_total', 'floor_current', 'ceiling_height']
NUMERIC = ['bedrooms', 'toilet', 'floor_current', 'floor_total', 'total_square', 'rooms',
           'balcony_area', 'balcony_count', 'veranda_area', 'loggia_area', 'is_mansard', 'is_addaptived']
MEASURES = ['ceiling_height', 'floor_total', 'floor_current', 'toilet', 'rooms']
MATCH = ['total_square', 'rooms', 'bedrooms', 'floor_total', 'toilet']
SAME_FLAT = ['dist', 'total_square', 'floor_current', 'floor_total', 'rooms', 'bedrooms', 'toilet']
CAT = ['dist', 'raion', 'centre_zone', 'status']
PLACE_CATS = ['metro', 'park', 'school', 'mall', 'hospital', 'sport', 'transport_hub', 'university', 'entertainment']
CLF_NUM = ['total_square', 'rooms', 'bedrooms', 'floor_current', 'floor_total', 'toilet',
           'balcony_area', 'loggia_area', 'ceiling_height']
