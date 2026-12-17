// Copyright 2026 Unitree G1 Development Environment Contributors
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

#include "g1_control_nodes/g1_control_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<G1ControlNode>();
  RCLCPP_INFO(node->get_logger(), "Hello G1! ROS 2 Humble node is running inside CLion.");
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
