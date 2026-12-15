#include <algorithm>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>

// 棋盘格内部角点规格
const cv::Size boardSize(9, 6);

// 双检测器机制
std::string detectCorners(
    const cv::Mat& image,
    std::vector<cv::Point2f>& corners)
{
    // 第一种方法：SB检测器
    bool found = cv::findChessboardCornersSB(
        image,
        boardSize,
        corners,
        cv::CALIB_CB_EXHAUSTIVE |
        cv::CALIB_CB_ACCURACY
    );

    if (found && corners.size() == 54)
    {
        return "SB";
    }

    corners.clear();

    // 第二种方法：传统检测器
    found = cv::findChessboardCorners(
        image,
        boardSize,
        corners,
        cv::CALIB_CB_ADAPTIVE_THRESH |
        cv::CALIB_CB_NORMALIZE_IMAGE
    );

    if (found && corners.size() == 54)
    {
        // 亚像素角点优化
        cv::cornerSubPix(
            image,
            corners,
            cv::Size(11, 11),
            cv::Size(-1, -1),
            cv::TermCriteria(
                cv::TermCriteria::EPS |
                cv::TermCriteria::MAX_ITER,
                30,
                0.01
            )
        );

        return "Classic";
    }

    corners.clear();
    return "Failed";
}

int main()
{
    // 1. 双目图像编号
    std::vector<std::string> ids = {
        "01", "02", "03", "04", "05",
        "06", "07", "08", "09",
        "11", "12", "13", "14"
    };

    int validPairs = 0;
    int failedPairs = 0;
    int warningPairs = 0;
int correctedPairs = 0;
    // 创建检测结果目录
    std::filesystem::create_directories("detected");

    // 2. 遍历所有双目图像
    for (const auto& id : ids)
    {
        std::string leftPath =
            "data/left" + id + ".jpg";

        std::string rightPath =
            "data/right" + id + ".jpg";

        cv::Mat left = cv::imread(
            leftPath, cv::IMREAD_GRAYSCALE
        );

        cv::Mat right = cv::imread(
            rightPath, cv::IMREAD_GRAYSCALE
        );

        // 3. 检查图像
        if (left.empty() || right.empty() ||
            left.size() != cv::Size(640, 480) ||
            right.size() != left.size())
        {
            std::cout << "Pair " << id
                      << ": Image error\n";

            failedPairs++;
            continue;
        }

        // 4. 分别检测左右角点
        std::vector<cv::Point2f> leftCorners;
        std::vector<cv::Point2f> rightCorners;

        std::string leftMethod =
            detectCorners(left, leftCorners);

        std::string rightMethod =
            detectCorners(right, rightCorners);

        std::cout << "Pair " << id
                  << " | Left: " << leftMethod
                  << " (" << leftCorners.size() << ")"
                  << " | Right: " << rightMethod
                  << " (" << rightCorners.size() << ")";

        // 5. 检查双目检测是否成功
        if (leftMethod == "Failed" ||
            rightMethod == "Failed")
        {
            failedPairs++;

            std::cout << " | FAILED\n";
            continue;
        }

       // 6. 检查并修复左右角点排列方向
cv::Point2f leftRow =
    leftCorners[8] - leftCorners[0];

cv::Point2f rightRow =
    rightCorners[8] - rightCorners[0];

cv::Point2f leftCol =
    leftCorners[45] - leftCorners[0];

cv::Point2f rightCol =
    rightCorners[45] - rightCorners[0];

double rowDot = leftRow.dot(rightRow);
double colDot = leftCol.dot(rightCol);

// 两个方向均相反，判断为可能的180度编号反转
if (rowDot < 0 && colDot < 0)
{
    std::reverse(
        rightCorners.begin(),
        rightCorners.end()
    );

    correctedPairs++;

    std::cout << " | ORDER CORRECTED\n";
}
else if (rowDot <= 0 || colDot <= 0)
{
    warningPairs++;

    std::cout << " | ORDER WARNING\n";
}
else
{
    std::cout << " | OK\n";
}
        // 7. 绘制检测结果
        cv::Mat leftColor, rightColor;

        cv::cvtColor(
            left, leftColor, cv::COLOR_GRAY2BGR
        );

        cv::cvtColor(
            right, rightColor, cv::COLOR_GRAY2BGR
        );

        cv::drawChessboardCorners(
            leftColor, boardSize, leftCorners, true
        );

        cv::drawChessboardCorners(
            rightColor, boardSize, rightCorners, true
        );

        // 标记关键角点编号
        for (int index : {0, 8, 45, 53})
        {
            cv::putText(
                leftColor,
                std::to_string(index),
                leftCorners[index],
                cv::FONT_HERSHEY_SIMPLEX,
                0.7,
                cv::Scalar(0, 255, 255),
                2
            );

            cv::putText(
                rightColor,
                std::to_string(index),
                rightCorners[index],
                cv::FONT_HERSHEY_SIMPLEX,
                0.7,
                cv::Scalar(0, 255, 255),
                2
            );
        }

        // 8. 拼接并保存结果
        cv::Mat comparison;

        cv::hconcat(
            leftColor, rightColor, comparison
        );

        if (!cv::imwrite(
            "detected/pair" + id + ".jpg",
            comparison))
        {
            std::cerr << "Failed to save pair "
                      << id << '\n';
            return 1;
        }

        validPairs++;
    }

    // 9. 输出统计结果
    std::cout << "\n===== Stereo Detection Summary =====\n";

    std::cout << "Total pairs: "
              << ids.size() << '\n';

    std::cout << "Valid detection pairs: "
              << validPairs << '\n';

    std::cout << "Failed pairs: "
              << failedPairs << '\n';

    std::cout << "Order warning pairs: "
              << warningPairs << '\n';
std::cout << "Corrected order pairs: "
          << correctedPairs << '\n';
    std::cout << "Total corner observations: "
              << validPairs * 54 * 2 << '\n';

    std::cout << "Results saved to detected/\n";

    return 0;
}
