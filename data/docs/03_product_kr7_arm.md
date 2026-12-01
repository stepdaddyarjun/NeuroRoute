# KR-7 Collaborative Robot Arm: Product Specification

Document KR7-SPEC-2.3, released 11 April 2023, last updated 3 March 2025. Product manager: Sofia Brandt.

## Overview

The KR-7 is Kestrel's 6-axis collaborative robot arm for pick-and-place, machine tending and light assembly.
It is designed to work next to people without a safety fence when a risk assessment allows it. The KR-7 launched
on 11 April 2023 and is built in the Rotterdam factory.

## Key specifications

| Property | Value |
|----------|-------|
| Axes | 6 |
| Rated payload | 7 kg |
| Maximum reach | 850 mm |
| Pose repeatability | ±0.02 mm |
| Arm weight | 24.5 kg |
| Maximum tool speed | 2.1 m/s |
| Power supply | 48 V DC, 600 W typical |
| Protection rating | IP54 |
| Operating temperature | 0 °C to 45 °C |
| Noise level | below 62 dB(A) |
| Mounting | floor, wall or ceiling |

## Joint ranges

Joints 1, 4, 5 and 6 rotate ±360 degrees. Joint 2 rotates ±150 degrees and joint 3 rotates ±165 degrees.
The maximum joint speed is 180 degrees per second for joints 1 to 3 and 225 degrees per second for joints 4 to 6.

## Safety functions

The KR-7 has 17 configurable safety functions, including force limiting, speed and separation monitoring, and
safe zones. The default collaborative force limit is 150 N. The safety system is certified to PL d, Category 3.
An emergency stop brings the arm to a halt within 300 ms at full speed.

## Controller and software

The arm ships with the KC-2 controller and the KestrelOS 5 software. Programs are written in the graphical
editor or in Python through the Kestrel SDK. The controller has 16 digital inputs, 16 digital outputs and
2 analogue inputs. Communication interfaces: Ethernet/IP, Modbus TCP and ROS 2.

## Pricing

The list price of the KR-7 is EUR 18,900 including the KC-2 controller and a teach pendant. A gripper starter kit
costs EUR 2,350. Volume discounts start at 10 units. Prices exclude VAT and shipping.

## Maintenance

The recommended service interval is every 20,000 operating hours or 4 years, whichever comes first. The
harmonic drives in joints 1 to 3 are the main wear parts. Warranty terms are in the Warranty and Refund Policy.

## Comparison with the previous model

The KR-7 replaced the KR-5. Compared with the KR-5, payload increased from 5 kg to 7 kg, reach increased from
700 mm to 850 mm, and arm weight dropped from 27 kg to 24.5 kg.
