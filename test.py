##########################################################################

# Tests for DoG Saliency
# Copyright (c) 2020 Ryan Lail, Durham University, UK

##########################################################################

import os
import cv2
from saliencyDoG import SaliencyDoG

##########################################################################

ORIGINAL_DIR = 'test'+os.sep+'samples'+os.sep
TRUTH_DIR = 'test'+os.sep+'true_saliency_maps'+os.sep

##########################################################################

# check images match to within 1 grey level (as rounding differs slightly
# between OpenCV versions and when using OpenCL hardware acceleration)


def images_match(image1, image2):
    return ((image1.shape == image2.shape)
            and (cv2.norm(image1, image2, cv2.NORM_INF) <= 1))

##########################################################################


class TestClass:

    def test_one(self):

        # default test

        test_img = cv2.imread(ORIGINAL_DIR + 'fig_2.png')
        test_saliency_mapper = SaliencyDoG()
        test_map = test_saliency_mapper.generate_saliency(test_img)
        test_map_truth = cv2.imread(TRUTH_DIR + 'fig_2_saliency.png',
                                    0)
        assert images_match(cv2.UMat.get(test_map), test_map_truth)

    def test_two(self):

        # 3 channel test

        test_img = cv2.imread(ORIGINAL_DIR + 'fig_2.png')
        test_saliency_mapper = SaliencyDoG(ch_3=True)
        test_map = test_saliency_mapper.generate_saliency(test_img)
        test_map_truth = cv2.imread(TRUTH_DIR + 'fig_2_saliency_3_ch.png',
                                    0)
        assert images_match(cv2.UMat.get(test_map), test_map_truth)

    def test_three(self):

        # low pass filter test

        test_img = cv2.imread(ORIGINAL_DIR + 'fig_2.png')
        test_saliency_mapper = SaliencyDoG(low_pass_filter=True)
        test_map = test_saliency_mapper.generate_saliency(test_img)
        test_map_truth = cv2.imread(TRUTH_DIR + 'fig_2_saliency_lp.png',
                                    0)
        assert images_match(cv2.UMat.get(test_map), test_map_truth)

    def test_four(self):

        # multi later map test

        test_img = cv2.imread(ORIGINAL_DIR + 'fig_2.png')
        test_saliency_mapper = SaliencyDoG(multi_layer_map=True)
        test_map = test_saliency_mapper.generate_saliency(test_img)
        test_map_truth = cv2.imread(TRUTH_DIR + 'fig_2_saliency_mlm.png',
                                    0)
        assert images_match(cv2.UMat.get(test_map), test_map_truth)

##########################################################################
