# project-driver-view2bev

## Bird's-Eye View Transformation and Road Scene Analysis

This project explores Bird's-Eye View (BEV) representation for road scene understanding, starting from geometry-based perspective transformation and progressing toward learning-based BEV approaches.

The initial experiments focus on understanding the principles and practical limitations of homography-based BEV transformation in real-world road scenes. Based on these observations, the project investigates learning-based BEV representation methods such as BEVFormer.

## Project Motivation

Bird's-Eye View representation provides a spatially structured perspective of road scenes and is widely used in autonomous driving perception.

To understand the transition from geometric transformation to learning-based BEV representation, I first implemented a perspective transformation pipeline using OpenCV and analyzed its limitations under real-world road conditions.

The experiments revealed several challenges, including:

- Sensitivity to lane detection errors
- Severe distortion near the vanishing point
- Instability on curved roads
- Limitations of the planar road assumption
- Difficulty handling dynamic objects

These observations motivated further exploration of learning-based BEV representation methods.

## Pipeline

```text
Road Scene Input
        ↓
Lane Detection (HoughLinesP)
        ↓
Lane-based ROI Estimation
        ↓
Perspective Transformation
        ↓
Bird's-Eye View
        ↓
Limitation Analysis
        ↓
Learning-based BEV Representation
