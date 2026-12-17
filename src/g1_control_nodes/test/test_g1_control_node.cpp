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

#include <gtest/gtest.h>

#include "g1_control_nodes/g1_control_node.hpp"
#include "rclcpp/rclcpp.hpp"

class G1ControlNodeTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite()
  {
    if (!rclcpp::ok()) {
      rclcpp::init(0, nullptr);
    }
  }

  static void TearDownTestSuite()
  {
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
  }
};

TEST_F(G1ControlNodeTest, TestNodeCreation) {
  ASSERT_NO_THROW(
  {
    auto node = std::make_shared<G1ControlNode>();
  });
}

TEST_F(G1ControlNodeTest, TestNodeName) {
  auto node = std::make_shared<G1ControlNode>();
  EXPECT_EQ(std::string(node->get_name()), "g1_control_node");
}

TEST_F(G1ControlNodeTest, TestLoggerExists) {
  auto node = std::make_shared<G1ControlNode>();
  auto logger = node->get_logger();
  // Logger name follows the node name
  EXPECT_EQ(std::string(logger.get_name()), "g1_control_node");
}

TEST_F(G1ControlNodeTest, TestNodeIsRclcppNode) {
  auto node = std::make_shared<G1ControlNode>();
  // Verify it is a valid rclcpp::Node via the base class interface
  rclcpp::Node * base_ptr = node.get();
  ASSERT_NE(base_ptr, nullptr);
  EXPECT_EQ(std::string(base_ptr->get_name()), "g1_control_node");
}
