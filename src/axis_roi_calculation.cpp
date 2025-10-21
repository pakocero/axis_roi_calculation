#include <cstdio>
#include <functional>
#include "rclcpp/rclcpp.hpp"
#include "cv_bridge/cv_bridge.h"
#include "opencv4/opencv2/opencv.hpp"
#include "opencv4/opencv2/highgui.hpp"

typedef struct QRRegion 
{
  cv::Rect bbox;
  double corner_density;
  int corner_count;
} QRRegion;

class axis_image_proc_node : public rclcpp::Node
{
  public:
  axis_image_proc_node(const std::string & node_name);
  void image_cb(sensor_msgs::msg::CompressedImage::ConstSharedPtr img);
  cv::Mat image_contrast(const cv::Mat& in);
  cv::Mat image_sharpness(const cv::Mat& in);
  cv::Mat canny_edge_detection(const cv::Mat& in);
  cv::Mat corner_detection(const cv::Mat& in);
  cv::Mat corner_detection_afshin(const cv::Mat& in);
  std::vector<QRRegion> calculate_corner_density(const cv::Mat& in);
  std::vector<QRRegion> merge_overlapping_regions(const std::vector<QRRegion>& regions, double overlap_threshold = 0.5);
  cv::Mat draw_QR_roi(const cv::Mat& image, const std::vector<QRRegion>& candidates);
  cv::Mat corners_noise_filter(const cv::Mat& in);
  void publish_images();
  void run();


  private:
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr _image_sub;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr _corr_img_pub;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr _corn_img_pub;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr _roi_img_pub;
  // TODO corner publisher

  // Objects
  sensor_msgs::msg::CompressedImage _current_img;
  cv::Mat _current_img_mat;
  cv::Mat _corrected_img_mat;
  cv::Mat _corners_img_mat;
  cv::Mat _roi_img_mat;
  rclcpp::TimerBase::SharedPtr _timer;

  // flags
  bool _new_img = false;

  // PARAMETERS
  std::string _input_img_topic_name;
  std::string _output_img_topic_name;
  double _input_frame_rate;

  // contrast correction
  int _img_correction_type; // 0: no correction, 1: alpha-beta correction, 2: gamma correction
  double _alpha;
  double _beta;
  double _gamma;
  
  // sharpness
  bool _use_sharpness;
  double _gaussian_blur_sigma;
  double _sharpness_intensity;

  // corner detection
  int _gradient_detail;
  int _feature_aggregation_blocksize;
  double _harris_coefficient;
  int _corners_threshold;
  int _corners_dilation_size;

  // post corner detection noise filter
  bool _use_corners_noise_filter;
  double _noise_filter_sigma;

  // corner density calculation for QR code candidates
  int _grid_size_pixels;
  double _candidate_corner_density_threshold;
  int _candidate_corner_count_threshold;
  double _merge_regions_threshold;
};

axis_image_proc_node::axis_image_proc_node(const std::string & node_name) : Node(node_name)
{
  this->declare_parameter("axis_roi_calculation.input_img_topic_name", "/image/compressed");
  this->declare_parameter("axis_roi_calculation.output_img_topic_name", "/corr_image/compressed");
  this->declare_parameter("axis_roi_calculation.input_frame_rate", 30.0);

  // contrast correction
  this->declare_parameter("axis_roi_calculation.img_correction_type", 0);
  this->declare_parameter("axis_roi_calculation.alpha", 1.0);
  this->declare_parameter("axis_roi_calculation.beta", 0.0);
  this->declare_parameter("axis_roi_calculation.gamma", 1.0);

  // add sharpness
  this->declare_parameter("axis_roi_calculation.use_sharpness", true);
  this->declare_parameter("axis_roi_calculation.gaussian_blur_sigma", 3.0);
  this->declare_parameter("axis_roi_calculation.sharpness_intensity", 0.0);

  // corner detection
  this->declare_parameter("axis_roi_calculation.feature_aggregation_blocksize", 2);
  this->declare_parameter("axis_roi_calculation.gradient_detail", 3);
  this->declare_parameter("axis_roi_calculation.harris_coefficient", 0.04);
  this->declare_parameter("axis_roi_calculation.corners_threshold", 50);
  this->declare_parameter("axis_roi_calculation.corners_dilation_size", 3);

  // post corner detection noise filter
  this->declare_parameter("axis_roi_calculation.use_corners_noise_filter", true);
  this->declare_parameter("axis_roi_calculation.noise_filter_sigma", 3.0);

  // corner density calculation for QR code candidates
  this->declare_parameter("axis_roi_calculation.grid_size_pixels", 20);
  this->declare_parameter("axis_roi_calculation.candidate_corner_density_threshold", 0.1);
  this->declare_parameter("axis_roi_calculation.candidate_corner_count_threshold", 10);
  this->declare_parameter("axis_roi_calculation.merge_regions_threshold", 0.5);

  _input_img_topic_name = this->get_parameter("axis_roi_calculation.input_img_topic_name").get_value<std::string>();
  _output_img_topic_name = this->get_parameter("axis_roi_calculation.output_img_topic_name").get_value<std::string>();
  _input_frame_rate = this->get_parameter("axis_roi_calculation.input_frame_rate").get_value<double>();

  _img_correction_type = this->get_parameter("axis_roi_calculation.img_correction_type").get_value<int>();
  _alpha = this->get_parameter("axis_roi_calculation.alpha").get_value<double>();
  _beta = this->get_parameter("axis_roi_calculation.beta").get_value<double>();
  _gamma = this->get_parameter("axis_roi_calculation.gamma").get_value<double>();

  _use_sharpness = this->get_parameter("axis_roi_calculation.use_sharpness").get_value<bool>();
  _gaussian_blur_sigma = this->get_parameter("axis_roi_calculation.gaussian_blur_sigma").get_value<double>();
  _sharpness_intensity = this->get_parameter("axis_roi_calculation.sharpness_intensity").get_value<double>();

  _feature_aggregation_blocksize = this->get_parameter("axis_roi_calculation.feature_aggregation_blocksize").get_value<int>();
  _gradient_detail = this->get_parameter("axis_roi_calculation.gradient_detail").get_value<int>();
  _harris_coefficient = this->get_parameter("axis_roi_calculation.harris_coefficient").get_value<double>();
  _corners_threshold = this->get_parameter("axis_roi_calculation.corners_threshold").get_value<int>();
  _corners_dilation_size = this->get_parameter("axis_roi_calculation.corners_dilation_size").get_value<int>();

  _use_corners_noise_filter = this->get_parameter("axis_roi_calculation.use_corners_noise_filter").get_value<bool>();
  _noise_filter_sigma = this->get_parameter("axis_roi_calculation.noise_filter_sigma").get_value<double>();

  _grid_size_pixels = this->get_parameter("axis_roi_calculation.grid_size_pixels").get_value<int>();
  _candidate_corner_density_threshold = this->get_parameter("axis_roi_calculation.candidate_corner_density_threshold").get_value<double>();
  _candidate_corner_count_threshold = this->get_parameter("axis_roi_calculation.candidate_corner_count_threshold").get_value<int>();
  _merge_regions_threshold = this->get_parameter("axis_roi_calculation.merge_regions_threshold").get_value<double>();

  using namespace std::placeholders;
  const rclcpp::QoS best_effort_qos = rclcpp::QoS(10).best_effort().keep_last(10);
  _image_sub = this->create_subscription<sensor_msgs::msg::CompressedImage>(_input_img_topic_name, best_effort_qos, std::bind(&axis_image_proc_node::image_cb, this, _1));
  _corr_img_pub = this->create_publisher<sensor_msgs::msg::CompressedImage>(_output_img_topic_name, best_effort_qos);
  _corn_img_pub = this->create_publisher<sensor_msgs::msg::CompressedImage>("/corners_image/compressed", best_effort_qos);
  _roi_img_pub = this->create_publisher<sensor_msgs::msg::CompressedImage>("/roi_image/compressed", best_effort_qos);

  using namespace std::chrono_literals;
  _timer = this->create_wall_timer(std::chrono::duration<float> (1/_input_frame_rate), std::bind(&axis_image_proc_node::run, this));
}

void axis_image_proc_node::image_cb(sensor_msgs::msg::CompressedImage::ConstSharedPtr img)
{
  this->_current_img = *img;

  _current_img_mat = cv::imdecode(cv::Mat(img->data), cv::IMREAD_GRAYSCALE);
  // cv::Mat input;
  // input = cv::imdecode(cv::Mat(img->data), cv::IMREAD_COLOR);
  // cv::cvtColor(input, input, cv::COLOR_BGR2HSV);
  // std::vector<cv::Mat> splitted;
  // cv::split(input, splitted);
  // _current_img_mat = splitted[2];

  if (_current_img_mat.empty()) 
  {
      RCLCPP_ERROR(this->get_logger(), "Failed to decode image");
      return;
  }
  _new_img = true;
}

cv::Mat axis_image_proc_node::image_contrast(const cv::Mat& in)
{
  if(_img_correction_type == 0) // no correction
  {
    return in;
  }
  else if(_img_correction_type == 1) // alpha-beta correction
  {
    cv::Mat out = cv::Mat::zeros( in.size(), in.type() );

    in.convertTo(out, -1, _alpha, _beta);
    return out;
  }
  else if(_img_correction_type == 2) // gamma correction
  {
    cv::Mat out = cv::Mat::zeros( in.size(), in.type() );

    cv::Mat lookUpTable(1, 256, CV_8U);
    uchar* p = lookUpTable.ptr();
    for( int i = 0; i < 256; ++i)
    {
      p[i] = cv::saturate_cast<uchar>(pow(i / 255.0, _gamma) * 255.0);
    }
    out = in.clone();
    cv::LUT(in, lookUpTable, out);
    return out;
  }
  else 
  {
    RCLCPP_ERROR(this->get_logger(), "Invalid image correction type");
    return in;
  }
  
}

cv::Mat axis_image_proc_node::image_sharpness(const cv::Mat& in)
{
  if(!_use_sharpness) return in;

  cv::Mat out = cv::Mat::zeros(in.size(), in.type());
  
  double _sharpness_original_img_weight, _sharpness_blurred_img_weight;
  _sharpness_blurred_img_weight = -_sharpness_intensity;
  _sharpness_original_img_weight = 1 - _sharpness_blurred_img_weight;
  cv::GaussianBlur(in, out, cv::Size(0, 0), _gaussian_blur_sigma);
  cv::addWeighted(in, _sharpness_original_img_weight, out, _sharpness_blurred_img_weight, 0, out);
  return out;
}

cv::Mat axis_image_proc_node::canny_edge_detection(const cv::Mat& in)
{
  cv::Mat blur, edges;

  cv::equalizeHist(in, blur);
 
  // Apply Gaussian blur
  cv::GaussianBlur(blur, blur, cv::Size(5, 5), 1.4);

  // Apply Canny Edge Detector
  cv::Canny(blur, edges, 100, 200);

  return edges;
}

cv::Mat axis_image_proc_node::corner_detection(const cv::Mat& in)
{
  cv::Mat corner_det_out;
  cv::cornerHarris(in, corner_det_out, _feature_aggregation_blocksize, _gradient_detail, _harris_coefficient);

  // Normalize to 0-255
  cv::Mat normalized, binary_corners;
  cv::normalize(corner_det_out, normalized, 0, 255, cv::NORM_MINMAX, CV_8UC1);

  // Threshold to get binary corner points
  cv::threshold(normalized, binary_corners, _corners_threshold, 255, cv::THRESH_BINARY);

  cv::Mat dilate_kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size( _corners_dilation_size, _corners_dilation_size ));
  cv::Mat out;
  cv::dilate(binary_corners, out, dilate_kernel);
  return out;
}

cv::Mat axis_image_proc_node::corner_detection_afshin(const cv::Mat& in)
{
  cv::Mat corner_det_out;
  cv::cornerHarris(in, corner_det_out, _feature_aggregation_blocksize, _gradient_detail, _harris_coefficient);

  // Normalize to 0-255
  cv::Mat normalized, binary_corners;
  cv::normalize(corner_det_out, normalized, 0, 255, cv::NORM_MINMAX, CV_8UC1);
  cv::convertScaleAbs(normalized, normalized);
  // Threshold to get binary corner points
  cv::threshold(normalized, binary_corners, _corners_threshold, 255, cv::THRESH_BINARY);

  cv::Mat dilate_kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size( _corners_dilation_size, _corners_dilation_size ));
  cv::Mat out;
  cv::dilate(binary_corners, out, dilate_kernel);
  return out;
}

std::vector<QRRegion> axis_image_proc_node::calculate_corner_density(const cv::Mat& in)
{
  std::vector<QRRegion> candidates;
  
  // Divide image into grid and analyze corner density
  for (int y = 0; y < in.rows - _grid_size_pixels; y += _grid_size_pixels/2) 
  {
      for (int x = 0; x < in.cols - _grid_size_pixels; x += _grid_size_pixels/2) 
      {
          cv::Rect roi_rect(x, y, _grid_size_pixels, _grid_size_pixels);
          cv::Mat roi = in(roi_rect);
          
          int corner_count = cv::countNonZero(roi);
          double density = static_cast<double>(corner_count) / (_grid_size_pixels * _grid_size_pixels);
          
          // QR codes typically have high corner density
          if (density > _candidate_corner_density_threshold && corner_count > _candidate_corner_count_threshold) 
          {
              candidates.push_back({roi_rect, density, corner_count});
          }
      }
  }

  return candidates;

}

std::vector<QRRegion> axis_image_proc_node::merge_overlapping_regions(const std::vector<QRRegion>& regions, double overlap_threshold)
{
    std::vector<QRRegion> merged;
    std::vector<bool> merged_flag(regions.size(), false);
    
    for (size_t i = 0; i < regions.size(); ++i) {
        if (merged_flag[i]) continue;
        
        cv::Rect current = regions[i].bbox;
        double total_density = regions[i].corner_density;
        int total_corners = regions[i].corner_count;
        int merge_count = 1;
        
        for (size_t j = i + 1; j < regions.size(); ++j) {
            if (merged_flag[j]) continue;
            
            cv::Rect intersection = current & regions[j].bbox;
            double overlap_area = intersection.area();
            double min_area = std::min(current.area(), regions[j].bbox.area());
            
            if (overlap_area / min_area > overlap_threshold) {
                current = current | regions[j].bbox;  // Union of rectangles
                total_density += regions[j].corner_density;
                total_corners += regions[j].corner_count;
                merge_count++;
                merged_flag[j] = true;
            }
        }
        
        merged.push_back({
            current, 
            total_density / merge_count, 
            total_corners / merge_count
        });
        merged_flag[i] = true;
    }
    
    return merged;
}

cv::Mat axis_image_proc_node::draw_QR_roi(const cv::Mat& image, const std::vector<QRRegion>& candidates)
{
  //Draw rectangles color coded by confidence (corner density)
  cv::Mat out;
  if (image.channels() == 1) 
  {
    // Convert grayscale to BGR for color drawing
    cv::cvtColor(image, out, cv::COLOR_GRAY2BGR);
  } 
  else 
  {
    image.copyTo(out);
  }
  
  if(candidates.empty()) return out;

  double red_threshold = _candidate_corner_density_threshold + 0.2;
  double yellow_threshold = _candidate_corner_density_threshold + 0.1;

  for(size_t i = 0; i<candidates.size(); i++)
  {
    cv::Scalar color;
    if (candidates[i].corner_density > red_threshold) {
        color = cv::Scalar(0, 0, 255);    // Red - high confidence
    } else if (candidates[i].corner_density > yellow_threshold) {
        color = cv::Scalar(0, 255, 255);  // Yellow - medium confidence
    } else {
        color = cv::Scalar(0, 255, 0);    // Green - low confidence
    }
    
    cv::rectangle(out, candidates[i].bbox, color, 2);
  }

  return out;

}

cv::Mat axis_image_proc_node::corners_noise_filter(const cv::Mat& in)
{
  if(!_use_corners_noise_filter) return in;

  cv::Mat blurred, normalized;
  //cv::GaussianBlur(in, blurred, cv::Size(0, 0), _noise_filter_sigma);
  //cv::boxFilter(in, blurred, -1, cv::Size(_noise_filter_sigma, _noise_filter_sigma), cv::Point(-1, -1), false);
  //cv::sqrBoxFilter(in, blurred, -1, cv::Size(_noise_filter_sigma, _noise_filter_sigma), cv::Point(-1, -1), false);
  cv::medianBlur(in, blurred, 2*_noise_filter_sigma + 1);
  //cv::bilateralFilter(in, blurred, 7, 0.0, _noise_filter_sigma);
  // Normalize to 0-255
  cv::normalize(blurred, normalized, 0, 255, cv::NORM_MINMAX, CV_8UC1);
  
  // Threshold to get binary corner points
  cv::Mat out;
  cv::threshold(normalized, out, 200, 255, cv::THRESH_BINARY);
  return normalized;

}

void axis_image_proc_node::publish_images()
{
  auto cv_contrast_image = std::make_shared<cv_bridge::CvImage>();
  sensor_msgs::msg::CompressedImage contrast_img;
  cv_contrast_image->header.stamp = rclcpp::Clock().now();
  cv_contrast_image->encoding = "mono8";
  cv_contrast_image->image = _corrected_img_mat;
  contrast_img = *cv_contrast_image->toCompressedImageMsg();
  _corr_img_pub->publish(contrast_img);

  auto cv_corners_image = std::make_shared<cv_bridge::CvImage>();
  sensor_msgs::msg::CompressedImage corners_img;
  cv_corners_image->header.stamp = rclcpp::Clock().now();
  cv_corners_image->encoding = "mono8";
  cv_corners_image->image = _corners_img_mat;
  corners_img = *cv_corners_image->toCompressedImageMsg();
  _corn_img_pub->publish(corners_img);

  auto cv_roi_image = std::make_shared<cv_bridge::CvImage>();
  sensor_msgs::msg::CompressedImage roi_img;
  cv_roi_image->header.stamp = rclcpp::Clock().now();
  cv_roi_image->encoding = "bgr8";
  cv_roi_image->image = _roi_img_mat;
  roi_img = *cv_roi_image->toCompressedImageMsg();
  _roi_img_pub->publish(roi_img);
}

void axis_image_proc_node::run()
{
  if(!_new_img) return;
  
  cv::Mat contrast_sharp_img, corners_img, roi_img;
  //cv::equalizeHist(_current_img_mat, _current_img_mat);
  contrast_sharp_img = image_contrast(_current_img_mat);
  contrast_sharp_img = image_sharpness(contrast_sharp_img);
  // contrast_sharp_img = canny_edge_detection(_current_img_mat);
  corners_img = corner_detection(contrast_sharp_img);
  corners_img = corners_noise_filter(corners_img);
  // corners_img = corner_detection_afshin(_current_img_mat);
  std::vector<QRRegion> candidates = calculate_corner_density(corners_img);
  candidates = merge_overlapping_regions(candidates, _merge_regions_threshold);
  roi_img = draw_QR_roi(contrast_sharp_img, candidates);

  _corrected_img_mat = contrast_sharp_img;
  _corners_img_mat = corners_img;
  _roi_img_mat = roi_img;
  publish_images();

}


int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<axis_image_proc_node>("ptz_manager");
  rclcpp::spin(node);
  rclcpp::shutdown();
}
