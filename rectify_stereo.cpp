#include <opencv2/opencv.hpp>
#include <iostream>

// 绘制水平极线
void drawLines(cv::Mat& image)
{
    for (int y = 0; y < image.rows; y += 30)
    {
        cv::line(
            image,
            cv::Point(0, y),
            cv::Point(image.cols - 1, y),
            cv::Scalar(0, 255, 0),
            1
        );
    }
}

int main()
{
    // 1. 读取双目标定参数
    cv::FileStorage fs(
        "stereo_calibration.yaml",
        cv::FileStorage::READ
    );

    if (!fs.isOpened())
    {
        std::cerr << "Cannot open YAML\n";
        return 1;
    }

    cv::Mat K1, D1, K2, D2, R, T;

    fs["K1"] >> K1;
    fs["D1"] >> D1;
    fs["K2"] >> K2;
    fs["D2"] >> D2;
    fs["R"] >> R;
    fs["T"] >> T;

    int width, height;

    fs["image_width"] >> width;
    fs["image_height"] >> height;

    fs.release();

    cv::Size imageSize(width, height);

    // 2. 定义立体校正参数
    cv::Mat R1, R2;
    cv::Mat P1, P2;
    cv::Mat Q;

    // 3. 计算双目立体校正矩阵
    cv::stereoRectify(
        K1, D1,
        K2, D2,
        imageSize,
        R, T,
        R1, R2,
        P1, P2,
        Q,
        cv::CALIB_ZERO_DISPARITY,
        0
    );

    // 4. 生成左右图像校正映射表
    cv::Mat mapLx, mapLy;
    cv::Mat mapRx, mapRy;

    cv::initUndistortRectifyMap(
        K1, D1, R1, P1,
        imageSize,
        CV_32FC1,
        mapLx, mapLy
    );

    cv::initUndistortRectifyMap(
        K2, D2, R2, P2,
        imageSize,
        CV_32FC1,
        mapRx, mapRy
    );

    // 5. 读取第一组双目图像
    cv::Mat left = cv::imread("data/left01.jpg");
    cv::Mat right = cv::imread("data/right01.jpg");

    if (left.empty() || right.empty() ||
        left.size() != imageSize ||
        right.size() != imageSize)
    {
        std::cerr << "Invalid stereo images\n";
        return 2;
    }

    // 6. 执行图像重映射
    cv::Mat leftRectified, rightRectified;

    cv::remap(
        left, leftRectified,
        mapLx, mapLy,
        cv::INTER_LINEAR
    );

    cv::remap(
        right, rightRectified,
        mapRx, mapRy,
        cv::INTER_LINEAR
    );

    // 7. 保存校正后的独立图像
    cv::imwrite(
        "rectified_left01.jpg",
        leftRectified
    );

    cv::imwrite(
        "rectified_right01.jpg",
        rightRectified
    );

    // 8. 制作校正前对比图
    cv::Mat before;

    cv::hconcat(left, right, before);

    drawLines(before);

    // 9. 制作校正后对比图
    cv::Mat after;

    cv::hconcat(
        leftRectified,
        rightRectified,
        after
    );

    drawLines(after);

    // 10. 保存对比结果
    cv::imwrite(
        "stereo_before.jpg", before
    );

    cv::imwrite(
        "stereo_after.jpg", after
    );

    cv::Mat comparison;

    cv::vconcat(before, after, comparison);

    cv::imwrite(
        "rectification_comparison.jpg",
        comparison
    );

    // 11. 保存立体校正参数
    cv::FileStorage out(
        "stereo_rectification.yaml",
        cv::FileStorage::WRITE
    );

    if (!out.isOpened())
    {
        std::cerr << "Cannot save YAML\n";
        return 3;
    }

    out << "image_width" << width;
    out << "image_height" << height;
    out << "alpha" << 0;

    out << "R1" << R1;
    out << "R2" << R2;
    out << "P1" << P1;
    out << "P2" << P2;
    out << "Q" << Q;

    out.release();

    // 12. 输出结果
    std::cout << "\n===== Stereo Rectification =====\n";

    std::cout << "R1:\n" << R1 << '\n';
    std::cout << "R2:\n" << R2 << '\n';

    std::cout << "P1:\n" << P1 << '\n';
    std::cout << "P2:\n" << P2 << '\n';

    std::cout << "Q:\n" << Q << '\n';

    std::cout << "\nRectification completed!\n";
    std::cout << "Saved: stereo_before.jpg\n";
    std::cout << "Saved: stereo_after.jpg\n";
    std::cout << "Saved: rectification_comparison.jpg\n";
    std::cout << "Saved: stereo_rectification.yaml\n";

    return 0;
}
