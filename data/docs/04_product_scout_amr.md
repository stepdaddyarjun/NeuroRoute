# Scout Autonomous Mobile Robot: Product Specification

Document SCOUT-SPEC-1.4, released 19 September 2024. Product manager: Ravi Menon.

## Overview

Scout is Kestrel's autonomous mobile robot (AMR) for moving totes, carts and pallets inside warehouses and
factories. Scout navigates with lidar and cameras, without floor markers or magnetic tape. It launched on
19 September 2024 and is assembled in Rotterdam.

## Key specifications

| Property | Value |
|----------|-------|
| Payload capacity | 150 kg |
| Towing capacity (with cart) | 300 kg |
| Maximum speed | 1.5 m/s |
| Dimensions (L x W x H) | 780 x 560 x 320 mm |
| Robot weight | 68 kg |
| Battery | lithium iron phosphate, 2.4 kWh |
| Runtime per charge | 10 hours |
| Charging time (10% to 90%) | 2.5 hours |
| Lidar range | 25 m |
| Navigation accuracy | ±10 mm at docking stations |
| Climbing ability | ramps up to 5% |
| Protection rating | IP52 |

## Navigation and safety

Scout uses two safety-rated lidar scanners for 360-degree coverage and a 3D camera to detect overhanging
obstacles. Speed is reduced automatically to 0.3 m/s when a person is closer than 1.2 m. Scout stops when an
obstacle is closer than 0.4 m.

## Fleet management

Fleets are managed through Kestrel FleetHub. One FleetHub server supports up to 80 robots. Traffic rules,
charging schedules and missions are configured in FleetHub. External systems connect through the Fleet API, whose
limits are described in the internal API rate limits document.

## Charging

Scout uses automatic docking chargers. Kestrel recommends 1 charger for every 4 robots in single-shift operation
and 1 charger for every 3 robots in two-shift operation. Opportunity charging during idle time is enabled by
default.

## Pricing

The list price of one Scout robot is EUR 32,500. A docking charger costs EUR 3,900. A FleetHub server licence costs
EUR 7,200 per year and includes software updates. Prices exclude VAT and installation.

## Deployment

A standard deployment for up to 10 robots takes 3 weeks: 1 week of site mapping, 1 week of mission setup and
1 week of supervised operation. Customers receive 2 days of operator training.

## Known limitations

Scout is not suitable for outdoor use, wet floors or ramps steeper than 5%. Shiny or glass walls can reduce lidar
accuracy; reflective tape is supplied to mark such surfaces. The battery is rated for 3,000 charge cycles before
capacity drops below 80%.
