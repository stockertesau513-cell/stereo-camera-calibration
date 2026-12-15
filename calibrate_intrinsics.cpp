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

    // 7. 定义左右相机参数
    cv::Mat K1, D1;
    cv::Mat K2, D2;

    std::vector<cv::Mat> rvecs1, tvecs1;
    std::vector<cv::Mat> rvecs2, tvecs2;

    // 8. 左相机内参标定
    double rmsLeft = cv::calibrateCamera(
        objectPoints,
        leftImagePoints,
        imageSize,
        K1,
        D1,
        rvecs1,
        tvecs1
    );

    // 9. 右相机内参标定
    double rmsRight = cv::calibrateCamera(
        objectPoints,
        rightImagePoints,
        imageSize,
        K2,
        D2,
        rvecs2,
        tvecs2
    );

    // 10. 输出标定结果
    std::cout << std::fixed
              << std::setprecision(6);

    std::cout << "\n===== Left Camera =====\n";
    std::cout << "K1:\n" << K1 << '\n';
    std::cout << "D1:\n" << D1 << '\n';
    std::cout << "RMS: "
              << rmsLeft << " px\n";

    std::cout << "\n===== Right Camera =====\n";
    std::cout << "K2:\n" << K2 << '\n';
    std::cout << "D2:\n" << D2 << '\n';
    std::cout << "RMS: "
              << rmsRight << " px\n";

    // 11. 保存标定参数
    cv::FileStorage fs(
        "stereo_intrinsics.yaml",
        cv::FileStorage::WRITE
    );

    if (!fs.isOpened())
    {
        std::cerr << "Cannot save YAML file\n";
        return 2;
    }

    fs << "image_width" << imageSize.width;
    fs << "image_height" << imageSize.height;
    fs << "square_size" << squareSize;

    fs << "K1" << K1;
    fs << "D1" << D1;

    fs << "K2" << K2;
    fs << "D2" << D2;

    fs << "rms_left" << rmsLeft;
    fs << "rms_right" << rmsRight;

    fs << "valid_pairs"
       << static_cast<int>(objectPoints.size());

    fs.release();

    std::cout << "\nValid pairs: "
              << objectPoints.size() << '\n';

    std::cout << "Saved: stereo_intrinsics.yaml\n";

    return 0;
}
