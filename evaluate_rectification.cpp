#include <fstream>
#include <cmath>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>

const cv::Size boardSize(9, 6);
const cv::Size imageSize(640, 480);

// 棋盘格边长暂设为1个单位
const float squareSize = 1.0f;

// 双检测器机制
bool detectCorners(
    const cv::Mat& image,
    std::vector<cv::Point2f>& corners)
{
    bool found = cv::findChessboardCornersSB(
        image, boardSize, corners,
        cv::CALIB_CB_EXHAUSTIVE |
        cv::CALIB_CB_ACCURACY
    );

    if (found && corners.size() == 54)
        return true;

    corners.clear();

    found = cv::findChessboardCorners(
        image, boardSize, corners,
        cv::CALIB_CB_ADAPTIVE_THRESH |
        cv::CALIB_CB_NORMALIZE_IMAGE
    );

    if (found && corners.size() == 54)
    {
        cv::cornerSubPix(
            image, corners,
            cv::Size(11, 11),
            cv::Size(-1, -1),
            cv::TermCriteria(
                cv::TermCriteria::EPS |
                cv::TermCriteria::MAX_ITER,
                30, 0.01
            )
        );

        return true;
    }

    return false;
}

int main()
{
    // 1. 图像编号
    std::vector<std::string> ids = {
        "01", "02", "03", "04", "05",
        "06", "07", "08", "09",
        "11", "12", "13", "14"
    };

    // 2. 生成棋盘格三维坐标
    std::vector<cv::Point3f> boardPoints;

    for (int y = 0; y < boardSize.height; y++)
    {
        for (int x = 0; x < boardSize.width; x++)
        {
            boardPoints.emplace_back(
                x * squareSize,
                y * squareSize,
                0.0f
            );
        }
    }

    // 3. 存储标定数据
    std::vector<std::vector<cv::Point3f>>
        objectPoints;

    std::vector<std::vector<cv::Point2f>>
        leftImagePoints;

    std::vector<std::vector<cv::Point2f>>
        rightImagePoints;

    // 4. 批量读取左右图像
    for (const auto& id : ids)
    {
        cv::Mat left = cv::imread(
            "data/left" + id + ".jpg",
            cv::IMREAD_GRAYSCALE
        );

        cv::Mat right = cv::imread(
            "data/right" + id + ".jpg",
            cv::IMREAD_GRAYSCALE
        );

        if (left.empty() || right.empty() ||
            left.size() != imageSize ||
            right.size() != imageSize)
        {
            std::cout << "Pair " << id
                      << ": Image error\n";
            continue;
        }

        std::vector<cv::Point2f> leftCorners;
        std::vector<cv::Point2f> rightCorners;

        if (!detectCorners(left, leftCorners) ||
            !detectCorners(right, rightCorners))
        {
            std::cout << "Pair " << id
                      << ": Detection failed\n";
            continue;
        }

        // 5. 检查并修复角点排列方向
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

        if (rowDot < 0 && colDot < 0)
        {
            std::reverse(
                rightCorners.begin(),
                rightCorners.end()
            );

            std::cout << "Pair " << id
                      << ": Order corrected\n";
        }
        else if (rowDot <= 0 || colDot <= 0)
        {
            std::cout << "Pair " << id
                      << ": Order warning, skipped\n";
            continue;
        }
        else
        {
            std::cout << "Pair " << id
                      << ": OK\n";
        }

        // 6. 保存有效标定数据
        objectPoints.push_back(boardPoints);
        leftImagePoints.push_back(leftCorners);
        rightImagePoints.push_back(rightCorners);
    }

    if (objectPoints.size() < 3)
    {
        std::cerr << "Not enough valid pairs\n";
        return 1;
    }

    
    
    // 7. 读取相机标定参数
    cv::FileStorage fs(
        "stereo_calibration.yaml",
        cv::FileStorage::READ
    );

    if (!fs.isOpened())
    {
        std::cerr << "Cannot open calibration YAML\n";
        return 2;
    }

    cv::Mat K1, D1, K2, D2;

    fs["K1"] >> K1;
    fs["D1"] >> D1;
    fs["K2"] >> K2;
    fs["D2"] >> D2;

    fs.release();

    // 8. 读取立体校正参数
    cv::FileStorage rect(
        "stereo_rectification.yaml",
        cv::FileStorage::READ
    );

    if (!rect.isOpened())
    {
        std::cerr << "Cannot open rectification YAML\n";
        return 3;
    }

    cv::Mat R1, R2, P1, P2;

    rect["R1"] >> R1;
    rect["R2"] >> R2;
    rect["P1"] >> P1;
    rect["P2"] >> P2;

    rect.release();

    if (leftImagePoints.size() != ids.size() ||
        rightImagePoints.size() != ids.size())
    {
        std::cerr << "Some pairs were skipped\n";
        return 4;
    }

    // 9. 创建CSV文件
    std::ofstream csv("rectification_errors.csv");

    if (!csv.is_open())
    {
        std::cerr << "Cannot create CSV\n";
        return 5;
    }

    csv << "Pair,Before_RMSE,After_RMSE\n";

    double sumBefore = 0.0;
    double sumAfter = 0.0;

    double squaredBefore = 0.0;
    double squaredAfter = 0.0;

    double maxBefore = 0.0;
    double maxAfter = 0.0;

    int count = 0;

    std::cout << std::fixed
              << std::setprecision(6);

    std::cout << "\n===== Rectification Evaluation =====\n";

    // 10. 遍历所有双目图像
    for (size_t i = 0;
         i < leftImagePoints.size(); i++)
    {
        std::vector<cv::Point2f> leftRectified;
        std::vector<cv::Point2f> rightRectified;

        // 对原始角点坐标进行立体校正
        cv::undistortPoints(
            leftImagePoints[i],
            leftRectified,
            K1, D1, R1, P1
        );

        cv::undistortPoints(
            rightImagePoints[i],
            rightRectified,
            K2, D2, R2, P2
        );

        double pairBefore = 0.0;
        double pairAfter = 0.0;

        // 11. 计算垂直像素误差
        for (size_t j = 0;
             j < leftRectified.size(); j++)
        {
            double before = std::abs(
                leftImagePoints[i][j].y -
                rightImagePoints[i][j].y
            );

            double after = std::abs(
                leftRectified[j].y -
                rightRectified[j].y
            );

            sumBefore += before;
            sumAfter += after;

            squaredBefore += before * before;
            squaredAfter += after * after;

            pairBefore += before * before;
            pairAfter += after * after;

            maxBefore = std::max(maxBefore, before);
            maxAfter = std::max(maxAfter, after);

            count++;
        }

        double rmsBefore = std::sqrt(
            pairBefore / leftRectified.size()
        );

        double rmsAfter = std::sqrt(
            pairAfter / leftRectified.size()
        );

        std::cout << "Pair " << ids[i]
                  << " | Before: " << rmsBefore
                  << " px"
                  << " | After: " << rmsAfter
                  << " px\n";

        csv << ids[i] << ","
            << rmsBefore << ","
            << rmsAfter << '\n';
    }

    csv.close();

    // 12. 计算总体误差
    double meanBefore = sumBefore / count;
    double meanAfter = sumAfter / count;

    double rmseBefore = std::sqrt(
        squaredBefore / count
    );

    double rmseAfter = std::sqrt(
        squaredAfter / count
    );

    double improvement =
        (1.0 - rmseAfter / rmseBefore) * 100.0;

    // 13. 输出统计结果
    std::cout << "\n===== Before Rectification =====\n";

    std::cout << "Mean error: "
              << meanBefore << " px\n";

    std::cout << "RMSE: "
              << rmseBefore << " px\n";

    std::cout << "Max error: "
              << maxBefore << " px\n";

    std::cout << "\n===== After Rectification =====\n";

    std::cout << "Mean error: "
              << meanAfter << " px\n";

    std::cout << "RMSE: "
              << rmseAfter << " px\n";

    std::cout << "Max error: "
              << maxAfter << " px\n";

    std::cout << "\n===== Summary =====\n";

    std::cout << "Corresponding points: "
              << count << '\n';

    std::cout << "RMSE reduction: "
              << improvement << " %\n";

    std::cout << "Saved: rectification_errors.csv\n";

    return 0;
}
