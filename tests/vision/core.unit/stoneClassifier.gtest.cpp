#include "vision/core/stoneClassifier.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <stdexcept>

namespace tengen::vision::core {
namespace gtest {

static constexpr int SIZE = StoneClassifier::PATCH_SIZE;

TEST(StoneClassifierUnit, NoPatches_NoResults) {
	StoneClassifier classifier;
	EXPECT_TRUE(classifier.classify({}).empty());
}

TEST(StoneClassifierUnit, WrongPatchSize_Throws) {
	StoneClassifier classifier;
	EXPECT_THROW(classifier.classify({cv::Mat(SIZE + 1, SIZE, CV_8UC3, cv::Scalar::all(0))}), std::invalid_argument);
}

} // namespace gtest
} // namespace tengen::vision::core
