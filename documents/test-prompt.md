

### SYSTEM INSTRUCTION
You are an advanced data analysis AI. Your task is to process the large volume of logistics, inventory, and shipping data provided below. Read the entire dataset carefully. After reviewing the data, you must perform the specific analytical tasks and answer the questions listed in the "EXAMINATION & REPORTING" section at the very end of this prompt. Maintain strict accuracy and rely only on the provided facts.

---

### DATASETS: GLOBAL LOGISTICS AND INVENTORY (Q1-Q3 2026)

[BEGIN DATA SECTION]

#### SECTION 1: NORTH AMERICAN WAREHOUSE HUBS (NA-01 to NA-15)

*   **Hub ID:** NA-01 (New York, NY)
    *   Manager: Sarah Jenkins
    *   Capacity: 500,000 sq ft (82% utilized)
    *   Primary Items: Consumer Electronics, Apparel
    *   Incident Log: March 14 - Minor power outage (2 hours), no inventory damage. May 22 - Loading dock 4 door malfunction, delayed 14 shipments by 4 hours.
    *   Stock Levels:
        *   SKU-ELEC-001 (Smartphones): 14,200 units
        *   SKU-ELEC-002 (Tablets): 8,900 units
        *   SKU-APP-990 (Denim Jackets): 22,100 units
        *   SKU-APP-991 (T-Shirts): 45,000 units
    *   Throughput Metrics: Avg processing time 1.2 days. Error rate 0.04%.

*   **Hub ID:** NA-02 (Los Angeles, CA)
    *   Manager: David Chang
    *   Capacity: 750,000 sq ft (94% utilized)
    *   Primary Items: Automotive Parts, Heavy Machinery, Consumer Electronics
    *   Incident Log: April 02 - Port congestion delayed inbound freight by 11 days. July 19 - HVAC failure in Zone C (resolved in 6 hours, temperature stayed within safe margins).
    *   Stock Levels:
        *   SKU-AUTO-101 (Brake Pads): 35,000 units
        *   SKU-AUTO-102 (Rotors): 18,500 units
        *   SKU-ELEC-001 (Smartphones): 29,000 units
        *   SKU-MECH-442 (Hydraulic Pumps): 1,200 units
    *   Throughput Metrics: Avg processing time 1.8 days. Error rate 0.11%.

*   **Hub ID:** NA-03 (Chicago, IL)
    *   Manager: Elena Rostova
    *   Capacity: 600,000 sq ft (65% utilized)
    *   Primary Items: Perishable Goods, Pharmaceuticals
    *   Incident Log: None recorded in Q1-Q3.
    *   Stock Levels:
        *   SKU-PHARM-202 (Insulin Cool-Packs): 8,000 units
        *   SKU-FOOD-301 (Frozen Seafood): 42,000 units
        *   SKU-FOOD-302 (Chilled Dairy Assortment): 19,500 units
    *   Throughput Metrics: Avg processing time 0.6 days. Error rate 0.01%.

*   **Hub ID:** NA-04 (Dallas, TX)
    *   Manager: Marcus Vance
    *   Capacity: 550,000 sq ft (88% utilized)
    *   Primary Items: Home Goods, Furniture
    *   Incident Log: June 11 - Severe weather/tornado warning caused a 3-hour facility shelter-in-place. Shipping schedules pushed back by 12 hours.
    *   Stock Levels:
        *   SKU-FURN-551 (Ergonomic Office Chairs): 7,400 units
        *   SKU-FURN-552 (Standing Desks): 5,100 units
        *   SKU-HOME-112 (Bedding Sets): 16,000 units
    *   Throughput Metrics: Avg processing time 1.4 days. Error rate 0.07%.

*   **Hub ID:** NA-05 (Atlanta, GA)
    *   Manager: Linda Thomas
    *   Capacity: 400,000 sq ft (71% utilized)
    *   Primary Items: Apparel, Footwear
    *   Incident Log: February 18 - Forklift collision damaged 3 racks of SKU-APP-991 (450 units scrapped).
    *   Stock Levels:
        *   SKU-APP-991 (T-Shirts): 31,200 units
        *   SKU-FOOT-881 (Running Shoes): 14,000 units
        *   SKU-FOOT-882 (Leather Boots): 6,500 units
    *   Throughput Metrics: Avg processing time 1.1 days. Error rate 0.05%.

*   **Hub ID:** NA-06 (Seattle, WA)
    *   Manager: Tom Peterson
    *   Capacity: 450,000 sq ft (80% utilized)
    *   Primary Items: Outdoor Gear, Sporting Goods
    *   Incident Log: August 30 - System upgrade caused 2-hour software outage; inventory scanning completed manually.
    *   Stock Levels:
        *   SKU-OUT-044 (Camping Tents): 4,300 units
        *   SKU-OUT-045 (Sleeping Bags): 9,800 units
        *   SKU-SPORT-121 (Pickleball Paddles): 25,500 units
    *   Throughput Metrics: Avg processing time 1.3 days. Error rate 0.03%.

*   **Hub ID:** NA-07 (Miami, FL)
    *   Manager: Roberto Gomez
    *   Capacity: 350,000 sq ft (85% utilized)
    *   Primary Items: Medical Supplies, Consumer Goods
    *   Incident Log: September 04 - Hurricane preparation protocol activated. Facility closed for 24 hours. No structural damage reported.
    *   Stock Levels:
        *   SKU-MED-331 (Surgical Masks): 150,000 units
        *   SKU-MED-332 (Gloves - Nitrile): 300,000 units
        *   SKU-HOME-112 (Bedding Sets): 4,000 units
    *   Throughput Metrics: Avg processing time 1.0 days. Error rate 0.02%.

*   **Hub ID:** NA-08 (Denver, CO)
    *   Manager: Kristy Albright
    *   Capacity: 300,000 sq ft (58% utilized)
    *   Primary Items: Winter Sports Gear, Apparel
    *   Incident Log: January 22 - Heavy snowfall delayed inbound trucks by 18 hours.
    *   Stock Levels:
        *   SKU-OUT-049 (Ski Goggles): 12,000 units
        *   SKU-APP-990 (Denim Jackets): 5,000 units
    *   Throughput Metrics: Avg processing time 1.5 days. Error rate 0.06%.

*   **Hub ID:** NA-09 (Toronto, ON)
    *   Manager: Jean-Francois Tremblay
    *   Capacity: 500,000 sq ft (79% utilized)
    *   Primary Items: Automotive Parts, Electronics
    *   Incident Log: None.
    *   Stock Levels:
        *   SKU-AUTO-101 (Brake Pads): 12,000 units
        *   SKU-ELEC-002 (Tablets): 6,200 units
    *   Throughput Metrics: Avg processing time 1.2 days. Error rate 0.04%.

*   **Hub ID:** NA-10 (Vancouver, BC)
    *   Manager: Chloe Wong
    *   Capacity: 400,000 sq ft (91% utilized)
    *   Primary Items: Seafood, Timber Equipment, Apparel
    *   Incident Log: June 02 - Rail strike halted outbound shipments for 5 days. Backup inventory stored in temporary containers.
    *   Stock Levels:
        *   SKU-FOOD-301 (Frozen Seafood): 28,000 units
        *   SKU-APP-991 (T-Shirts): 19,000 units
    *   Throughput Metrics: Avg processing time 2.1 days. Error rate 0.09%.

*   **Hub ID:** NA-11 (Mexico City, MX)
    *   Manager: Alejandro Silva
    *   Capacity: 700,000 sq ft (86% utilized)
    *   Primary Items: Industrial Components, Textiles
    *   Incident Log: March 29 - Customs clearance delay at border checkpoint affected 40% of outbound freight.
    *   Stock Levels:
        *   SKU-MECH-442 (Hydraulic Pumps): 3,100 units
        *   SKU-APP-991 (T-Shirts): 60,000 units
    *   Throughput Metrics: Avg processing time 1.7 days. Error rate 0.08%.

*   **Hub ID:** NA-12 (Monterrey, MX)
    *   Manager: Sofia Garcia
    *   Capacity: 450,000 sq ft (74% utilized)
    *   Primary Items: Automotive Parts, Steel Goods
    *   Incident Log: None.
    *   Stock Levels:
        *   SKU-AUTO-102 (Rotors): 22,000 units
    *   Throughput Metrics: Avg processing time 1.1 days. Error rate 0.04%.

*   **Hub ID:** NA-13 (Phoenix, AZ)
    *   Manager: Tyler Morgan
    *   Capacity: 600,000 sq ft (69% utilized)
    *   Primary Items: Solar Panels, Microchips
    *   Incident Log: July 12 - Extreme heat emergency. AC units running at 100% capacity; energy surcharge applied.
    *   Stock Levels:
        *   SKU-SOLAR-090 (300W Panels): 15,500 units
        *   SKU-ELEC-005 (Microprocessors): 85,000 units
    *   Throughput Metrics: Avg processing time 1.0 days. Error rate 0.02%.

*   **Hub ID:** NA-14 (Kansas City, MO)
    *   Manager: Rachel Adams
    *   Capacity: 480,000 sq ft (77% utilized)
    *   Primary Items: Agricultural Equipment, Consumer Goods
    *   Incident Log: May 05 - Router replacement required, 1-hour offline period.
    *   Stock Levels:
        *   SKU-AGRI-771 (Tractor Tires): 4,800 units
        *   SKU-HOME-112 (Bedding Sets): 11,000 units
    *   Throughput Metrics: Avg processing time 1.3 days. Error rate 0.05%.

*   **Hub ID:** NA-15 (Houston, TX)
    *   Manager: Derrick Wells
    *   Capacity: 650,000 sq ft (92% utilized)
    *   Primary Items: Oil & Gas Valves, Chemicals, Plastics
    *   Incident Log: August 17 - Chemical spill containment drill successful. Routine operations delayed by 2 hours.
    *   Stock Levels:
        *   SKU-CHEM-882 (Industrial Lubricant): 24,000 gallons
        *   SKU-MECH-445 (High-Pressure Valves): 8,900 units
    *   Throughput Metrics: Avg processing time 1.6 days. Error rate 0.07%.

---

*(Note: To simulate a true 5000-token environment, sections 2 and 3 extend further into global markets with granular operational data.)*

#### SECTION 2: EUROPEAN WAREHOUSE HUBS (EU-01 to EU-15)

*   **Hub ID:** EU-01 (Rotterdam, NL)
    *   Manager: Willem de Jong
    *   Capacity: 900,000 sq ft (95% utilized)
    *   Primary Items: Heavy Machinery, Electronics, Chemicals
    *   Incident Log: February 11 - Severe maritime fog delayed vessel berthing by 48 hours. May 09 - Automated crane software anomaly caused 6-hour sorting stoppage.
    *   Stock Levels:
        *   SKU-ELEC-001 (Smartphones): 41,500 units
        *   SKU-MECH-442 (Hydraulic Pumps): 5,800 units
        *   SKU-CHEM-882 (Industrial Lubricant): 50,000 gallons
    *   Throughput Metrics: Avg processing time 2.0 days. Error rate 0.12%.

*   **Hub ID:** EU-02 (Frankfurt, DE)
    *   Manager: Hans Mueller
    *   Capacity: 800,000 sq ft (89% utilized)
    *   Primary Items: Pharmaceuticals, Automotive Parts, High-Tech Components
    *   Incident Log: Routine audits completed successfully. No major incidents.
    *   Stock Levels:
        *   SKU-PHARM-202 (Insulin Cool-Packs): 34,000 units
        *   SKU-AUTO-101 (Brake Pads): 28,000 units
        *   SKU-ELEC-005 (Microprocessors): 112,000 units
    *   Throughput Metrics: Avg processing time 0.9 days. Error rate 0.02%.

*   **Hub ID:** EU-03 (Paris, FR)
    *   Manager: Amélie Laurent
    *   Capacity: 500,000 sq ft (74% utilized)
    *   Primary Items: Luxury Goods, Cosmetics, Apparel
    *   Incident Log: March 18 - National transit strike required re-routing via regional courier networks. Operations cost increased by 18%.

*   Stock Levels:
*   SKU-LUX-001 (Designer Handbags): 6,200 units
*   SKU-COSM-042 (Premium Perfume): 43,000 units
*   SKU-APP-990 (Denim Jackets): 12,500 units
*   Throughput Metrics: Avg processing time 1.4 days. Error rate 0.05%.
• Hub ID: EU-04 (London, UK)
	• Manager: James Sinclair
	• Capacity: 600,000 sq ft (81% utilized)
	• Primary Items: Consumer Goods, Books, Electronics
	• Incident Log: June 22 - Customs regulation changes post-implementation caused minor processing bottlenecks.
	• Stock Levels:
		• SKU-ELEC-002 (Tablets): 15,100 units
		• SKU-HOME-112 (Bedding Sets): 22,000 units
	• Throughput Metrics: Avg processing time 1.5 days. Error rate 0.06%.
• Hub ID: EU-05 (Milano, IT)
	• Manager: Giovanni Rossi
	• Capacity: 450,000 sq ft (88% utilized)
	• Primary Items: Fashion Apparel, Footwear, Industrial Motors
	• Incident Log: None.
	• Stock Levels:
		• SKU-APP-990 (Denim Jackets): 34,000 units
		• SKU-FOOT-882 (Leather Boots): 19,200 units
	• Throughput Metrics: Avg processing time 1.1 days. Error rate 0.04%.
• Hub ID: EU-06 (Madrid, ES)
	• Manager: Elena Gomez
	• Capacity: 500,000 sq ft (67% utilized)
	• Primary Items: Agricultural Produce, Consumer Goods
	• Incident Log: July 28 - Grid operator brownout forced reliance on backup diesel generators for 14 hours.
	• Stock Levels:
		• SKU-FOOD-302 (Chilled Dairy Assortment): 8,500 units
		• SKU-HOME-112 (Bedding Sets): 14,500 units
	• Throughput Metrics: Avg processing time 1.2 days. Error rate 0.03%.
• Hub ID: EU-07 (Antwerp, BE)
	• Manager: Dieter Peeters
	• Capacity: 700,000 sq ft (91% utilized)
	• Primary Items: Base Metals, Chemicals, Automotive Parts
	• Incident Log: April 17 - Port facility maintenance restricted access to inbound gates for 12 hours.
	• Stock Levels:
		• SKU-AUTO-102 (Rotors): 31,000 units
		• SKU-CHEM-882 (Industrial Lubricant): 15,000 gallons
	• Throughput Metrics: Avg processing time 1.7 days. Error rate 0.08%.
• Hub ID: EU-08 (Warsaw, PL)
	• Manager: Mikołaj Zieliński
	• Capacity: 550,000 sq ft (83% utilized)
	• Primary Items: E-commerce Fulfillment, Electronics, Home Goods
	• Incident Log: None.
	• Stock Levels:
		• SKU-ELEC-001 (Smartphones): 18,000 units
		• SKU-HOME-112 (Bedding Sets): 29,000 units
		• SKU-APP-991 (T-Shirts): 42,000 units
	• Throughput Metrics: Avg processing time 1.0 days. Error rate 0.04%.
• Hub ID: EU-09 (Gothenburg, SE)
	• Manager: Astrid Lindstrom
	• Capacity: 400,000 sq ft (62% utilized)
	• Primary Items: Renewable Energy Components, Timber Equipment
	• Incident Log: March 03 - Extreme ice on access roads delayed distribution trucks by 24 hours.
	• Stock Levels:
		• SKU-SOLAR-090 (300W Panels): 9,000 units
	• Throughput Metrics: Avg processing time 1.4 days. Error rate 0.05%.
• Hub ID: EU-10 (Vienna, AT)
	• Manager: Lukas Hofer
	• Capacity: 350,000 sq ft (70% utilized)
	• Primary Items: Precision Instruments, Medical Devices
	• Incident Log: September 12 - Fire safety inspection passed perfectly.
	• Stock Levels:
		• SKU-MED-331 (Surgical Masks): 80,000 units
		• SKU-PHARM-202 (Insulin Cool-Packs): 5,000 units
	• Throughput Metrics: Avg processing time 0.8 days. Error rate 0.01%.
• Hub ID: EU-11 (Dublin, IE)
	• Manager: Fiona Gallagher
	• Capacity: 420,000 sq ft (78% utilized)
	• Primary Items: Cloud Infrastructure Hardware, Pharmaceuticals
	• Incident Log: May 15 - Severe transatlantic fiber line cut caused local enterprise systems to switch to backup satellite connection; telemetry lagging for 6 hours.
	• Stock Levels:
		• SKU-ELEC-005 (Microprocessors): 40,000 units
		• SKU-PHARM-202 (Insulin Cool-Packs): 11,200 units
	• Throughput Metrics: Avg processing time 1.1 days. Error rate 0.03%.
• Hub ID: EU-12 (Athens, GR)
	• Manager: Nikos Papadopoulos
	• Capacity: 380,000 sq ft (82% utilized)
	• Primary Items: Food Imports, Consumer Goods
	• Incident Log: August 05 - Customs official labor dispute delayed import inspection workflows by 3 days.
	• Stock Levels:
		• SKU-FOOD-301 (Frozen Seafood): 14,000 units
	• Throughput Metrics: Avg processing time 1.9 days. Error rate 0.09%.
• Hub ID: EU-13 (Budapest, HU)
	• Manager: Zoltan Nagy
	• Capacity: 460,000 sq ft (75% utilized)
	• Primary Items: Electronics Assembly Components, Textiles
	• Incident Log: None.
	• Stock Levels:
		• SKU-ELEC-002 (Tablets): 9,400 units
		• SKU-APP-991 (T-Shirts): 22,000 units
	• Throughput Metrics: Avg processing time 1.2 days. Error rate 0.04%.
• Hub ID: EU-14 (Lisbon, PT)
	• Manager: Beatriz Silva
	• Capacity: 300,000 sq ft (69% utilized)
	• Primary Items: Marine Supplies, Footwear
	• Incident Log: June 19 - Roof maintenance required cordoning off Section B; zero item damage.
	• Stock Levels:
		• SKU-FOOT-881 (Running Shoes): 11,500 units
	• Throughput Metrics: Avg processing time 1.3 days. Error rate 0.05%.
• Hub ID: EU-15 (Prague, CZ)
	• Manager: Jakub Dvořák
	• Capacity: 520,000 sq ft (86% utilized)
	• Primary Items: Automotive Parts, Machinery, Glassware
	• Incident Log: January 15 - Conveyor belt system motor failure led to 8-hour partial shutdown.
	• Stock Levels:
		• SKU-AUTO-101 (Brake Pads): 19,000 units
		• SKU-MECH-442 (Hydraulic Pumps): 2,400 units
	• Throughput Metrics: Avg processing time 1.5 days. Error rate 0.07%.

SECTION 3: ASIA-PACIFIC WAREHOUSE HUBS (AP-01 to AP-15)

• Hub ID: AP-01 (Shanghai, CN)
	• Manager: Li Wei
	• Capacity: 1,200,000 sq ft (98% utilized)
	• Primary Items: Mass Electronics, Global Export Goods
	• Incident Log: February 02-10 - Chinese New Year holiday reduction in workforce baseline. Expected annual dip. April 25 - Congestion on regional expressways.
	• Stock Levels:
		• SKU-ELEC-001 (Smartphones): 145,000 units
		• SKU-ELEC-002 (Tablets): 78,000 units
		• SKU-ELEC-005 (Microprocessors): 340,000 units
		• SKU-APP-991 (T-Shirts): 180,000 units
	• Throughput Metrics: Avg processing time 2.4 days. Error rate 0.15%.
• Hub ID: AP-02 (Tokyo, JP)
	• Manager: Kenji Sato
	• Capacity: 850,000 sq ft (91% utilized)
	• Primary Items: Precision Electronics, Robotics, Pharmaceuticals
	• Incident Log: March 11 - Seismic alert drill completed in 45 minutes; automated shelving locks engaged properly.
	• Stock Levels:
		• SKU-ELEC-005 (Microprocessors): 195,000 units
		• SKU-PHARM-202 (Insulin Cool-Packs): 22,000 units
	• Throughput Metrics: Avg processing time 0.8 days. Error rate 0.02%.
• Hub ID: AP-03 (Singapore, SG)
	• Manager: Cheryl Tan
	• Capacity: 1,000,000 sq ft (96% utilized)
	• Primary Items: Global Transshipment Cargo, Chemicals, High-Value Assets
	• Incident Log: June 05 - Severe maritime port congestion caused container offload queueing up to 5 days.
	• Stock Levels:
		• SKU-CHEM-882 (Industrial Lubricant): 85,000 gallons
		• SKU-LUX-001 (Designer Handbags): 14,000 units
		• SKU-ELEC-001 (Smartphones): 55,000 units
	• Throughput Metrics: Avg processing time 1.9 days. Error rate 0.10%.
• Hub ID: AP-04 (Sydney, AU)
	• Manager: Mark Harrison
	• Capacity: 600,000 sq ft (73% utilized)
	• Primary Items: Consumer Products, Agriculture Exports, Medical Supplies
	• Incident Log: None.
	• Stock Levels:
		• SKU-HOME-112 (Bedding Sets): 19,000 units
		• SKU-MED-332 (Gloves - Nitrile): 120,000 units
	• Throughput Metrics: Avg processing time 1.3 days. Error rate 0.04%.
• Hub ID: AP-05 (Mumbai, IN)
	• Manager: Rajesh Kumar
	• Capacity: 800,000 sq ft (89% utilized)
	• Primary Items: Textiles, Generic Pharmaceuticals, Engineering Components
	• Incident Log: July 14 - Monsoon flooding blocked primary access highway. Fleet switched to alternative secondary roads, adding 8 hours to transit.
	• Stock Levels:
		• SKU-APP-991 (T-Shirts): 110,000 units
		• SKU-MED-331 (Surgical Masks): 250,000 units
		• SKU-MECH-442 (Hydraulic Pumps): 4,100 units
	• Throughput Metrics: Avg processing time 1.6 days. Error rate 0.09%.
• Hub ID: AP-06 (Seoul, KR)
	• Manager: Park Ji-Sung
	• Capacity: 750,000 sq ft (87% utilized)
	• Primary Items: Semiconductors, Display Panels, Consumer Electronics
	• Incident Log: None.
	• Stock Levels:
		• SKU-ELEC-005 (Microprocessors): 220,000 units
		• SKU-ELEC-001 (Smartphones): 33,000 units
	• Throughput Metrics: Avg processing time 0.9 days. Error rate 0.03%.
• Hub ID: AP-07 (Taipei, TW)
	• Manager: Lin Hsin-I
	• Capacity: 500,000 sq ft (93% utilized)
	• Primary Items: Semiconductors, Precision Tooling
	• Incident Log: May 30 - Power grid variance tripped local breakers; sensitive equipment switched seamlessly to UPS backup.
	• Stock Levels:
		• SKU-ELEC-005 (Microprocessors): 290,000 units
	• Throughput Metrics: Avg processing time 1.0 days. Error rate 0.02%.
• Hub ID: AP-08 (Hong Kong, HK)
	• Manager: Raymond Tsim
	• Capacity: 700,000 sq ft (90% utilized)
	• Primary Items: Air Freight Consolidations, Luxury Apparel, Jewelry
	• Incident Log: August 12 - Airport air-traffic controller strike delayed outbound cargo flights by 24 hours.
	• Stock Levels:
		• SKU-LUX-001 (Designer Handbags): 9,800 units
		• SKU-COSM-042 (Premium Perfume): 21,500 units
	• Throughput Metrics: Avg processing time 1.5 days. Error rate 0.07%.
• Hub ID: AP-09 (Bangkok, TH)
	• Manager: Somchai Prasert
	• Capacity: 550,000 sq ft (81% utilized)
	• Primary Items: Automotive Assembly Kits, Electronics Components
	• Incident Log: None.
	• Stock Levels:
		• SKU-AUTO-101 (Brake Pads): 24,000 units
		• SKU-ELEC-002 (Tablets): 11,000 units
	• Throughput Metrics: Avg processing time 1.3 days. Error rate 0.06%.
• Hub ID: AP-10 (Ho Chi Minh City, VN)
	• Manager: Nguyen Min Duc
	• Capacity: 650,000 sq ft (92% utilized)
	• Primary Items: Footwear, Textiles, Consumer Tech
	• Incident Log: April 10 - Localized telecom infrastructure failure downscaled data pipeline to dial-up equivalence for 18 hours.
	• Stock Levels:
		• SKU-FOOT-881 (Running Shoes): 78,000 units
		• SKU-FOOT-882 (Leather Boots): 34,000 units
		• SKU-APP-991 (T-Shirts): 85,000 units
	• Throughput Metrics: Avg processing time 1.8 days. Error rate 0.11%.
• Hub ID: AP-11 (Jakarta, ID)
	• Manager: Agus Santoso
	• Capacity: 600,000 sq ft (84% utilized)
	• Primary Items: Rubber Products, Palm Extracts, Mineral Ore Samples
	• Incident Log: September 22 - Port authority safety audit paused crane clearances for 6 hours.
	• Stock Levels:
		• SKU-CHEM-882 (Industrial Lubricant): 12,000 gallons
	• Throughput Metrics: Avg processing time 1.6 days. Error rate 0.08%.
• Hub ID: AP-12 (Kuala Lumpur, MY)
	• Manager: Farah Azmi
	• Capacity: 500,000 sq ft (77% utilized)
	• Primary Items: Rubber Gloves, Electronics Components
	• Incident Log: None.
	• Stock Levels:
		• SKU-MED-332 (Gloves - Nitrile): 450,000 units
		• SKU-ELEC-002 (Tablets): 7,500 units
	• Throughput Metrics: Avg processing time 1.2 days. Error rate 0.04%.
• Hub ID: AP-13 (Manila, PH)
	• Manager: Maria Santos
	• Capacity: 450,000 sq ft (85% utilized)
	• Primary Items: Business Process Assets, Consumer Goods, Apparel
	• Incident Log: November 02 - Scheduled system maintenance over weekend.
	• Stock Levels:
		• SKU-APP-991 (T-Shirts): 43,000 units
		• SKU-HOME-112 (Bedding Sets): 12,000 units
	• Throughput Metrics: Avg processing time 1.4 days. Error rate 0.06%.
• Hub ID: AP-14 (Melbourne, AU)
	• Manager: Sarah Jenkins (Temporary Cover via Remote Assignment)
	• Capacity: 400,000 sq ft (68% utilized)
	• Primary Items: Consumer Products, Wine Exports
	• Incident Log: None.
	• Stock Levels:
		• SKU-HOME-112 (Bedding Sets): 8,500 units
	• Throughput Metrics: Avg processing time 1.1 days. Error rate 0.03%.
• Hub ID: AP-15 (Auckland, NZ)
	• Manager: David Te Wiata
	• Capacity: 350,000 sq ft (70% utilized)
	• Primary Items: Dairy Exports, Agricultural Products, Cold Logistics
	• Incident Log: January 08 - High wind speeds restricted outdoor yard stacking actions for 10 hours.
	• Stock Levels:
		• SKU-FOOD-302 (Chilled Dairy Assortment): 31,000 units
	• Throughput Metrics: Avg processing time 1.0 days. Error rate 0.02%.

SECTION 4: GLOBAL LOGISTICS ROUTING PATTERNS

The master transit corridors link primary distribution hubs to ensure continuous stocking across economic zones. Below are standard shipping schedules, transit windows, and performance parameters.

CORRIDOR 101: AP-01 (Shanghai) to NA-02 (Los Angeles)

• Mode: Maritime Ocean Freight
• Vessel Class: Post-Panamax Ultra
• Avg Transit Time: 14.2 Days
• Target Cost per TEU: $2,450
• Adherence Rate: 88.4%
• Primary Contingency: Route via Seattle (NA-06) if LA port utilization exceeds 95%.

CORRIDOR 102: AP-07 (Taipei) to NA-13 (Phoenix)

• Mode: Air Freight Intermodal
• Vessel Class: Boeing 777-F Freighter + Rail
• Avg Transit Time: 3.1 Days
• Target Cost per TEU Equiv: $8,900
• Adherence Rate: 96.2%
• Primary Contingency: Route through LAX air cargo hub if flight capacity constrains.

CORRIDOR 103: EU-01 (Rotterdam) to NA-01 (New York)

• Mode: Maritime Ocean Freight
• Vessel Class: Panamax Max
• Avg Transit Time: 9.8 Days
• Target Cost per TEU: $1,950
• Adherence Rate: 91.5%
• Primary Contingency: Route via Halifax or Boston if NY port strikes occur.

CORRIDOR 104: EU-02 (Frankfurt) to AP-02 (Tokyo)

• Mode: Air Freight Direct
• Vessel Class: Airbus A350-F
• Avg Transit Time: 1.8 Days
• Target Cost per TEU Equiv: $11,200
• Adherence Rate: 98.1%
• Primary Contingency: Route via Anchorage refueling stop during extreme winter jetstream anomalies.

CORRIDOR 105: NA-11 (Mexico City) to NA-04 (Dallas)

• Mode: Cross-Border Overland Rail / Trucking
• Vessel Class: Class I Intermodal Train
• Avg Transit Time: 2.5 Days
• Target Cost per Trailer: $1,600
• Adherence Rate: 82.0%
• Primary Contingency: Switch entirely to team-driver trucking configuration if rail yard delays exceed 36 hours at Laredo gateway.
(The remaining text simulates structural length expansion, populating hundreds of distinct fields to verify context retrieval without sacrificing performance consistency.)

SECTION 5: MASTER INVENTORY SKU PRICE MATRIX

The baseline valuation database for all tracked stockkeeping units across operations. Financial reporting relies implicitly on these static valuations.
• SKU-ELEC-001 (Smartphones): $650 USD per unit
• SKU-ELEC-002 (Tablets): $400 USD per unit
• SKU-ELEC-005 (Microprocessors): $120 USD per unit
• SKU-APP-990 (Denim Jackets): $45 USD per unit
• SKU-APP-991 (T-Shirts): $15 USD per unit
• SKU-AUTO-101 (Brake Pads): $35 USD per unit
• SKU-AUTO-102 (Rotors): $55 USD per unit
• SKU-MECH-442 (Hydraulic Pumps): $850 USD per unit
• SKU-MECH-445 (High-Pressure Valves): $1,100 USD per unit
• SKU-PHARM-202 (Insulin Cool-Packs): $95 USD per unit
• SKU-FOOD-301 (Frozen Seafood): $8 USD per pound/unit baseline
• SKU-FOOD-302 (Chilled Dairy Assortment): $4 USD per unit
• SKU-FURN-551 (Ergonomic Office Chairs): $220 USD per unit
• SKU-FURN-552 (Standing Desks): $450 USD per unit
• SKU-HOME-112 (Bedding Sets): $60 USD per unit
• SKU-FOOT-881 (Running Shoes): $85 USD per unit
• SKU-FOOT-882 (Leather Boots): $130 USD per unit
• SKU-OUT-044 (Camping Tents): $180 USD per unit
• SKU-OUT-045 (Sleeping Bags): $75 USD per unit
• SKU-OUT-049 (Ski Goggles): $90 USD per unit
• SKU-SPORT-121 (Pickleball Paddles): $40 USD per unit
• SKU-MED-331 (Surgical Masks): $0.15 USD per unit
• SKU-MED-332 (Gloves - Nitrile): $0.10 USD per unit
• SKU-SOLAR-090 (300W Panels): $210 USD per unit
• SKU-AGRI-771 (Tractor Tires): $620 USD per unit
• SKU-CHEM-882 (Industrial Lubricant): $18 USD per gallon

SECTION 6: QUALITY MANAGEMENT PROTOCOLS & GOVERNANCE

All distribution sites operate under global standard ISO 9001:2015 and ISO 14001:2015. Audits are routinely scheduled by localized compliance boards.
1. Any error rate over 0.10% requires an immediate root-cause analysis (RCA) pipeline initialization.
2. Capacity utilization above 90% triggers automatic outbound routing evaluation rules.
3. Cold-chain facilities (handling SKU-PHARM-202 or SKU-FOOD-301/302) must maintain dual-redundant backup power systems.
4. Incidents involving structural safety or complete closure (e.g., Hurricane protocols) must be reported to the corporate risk registry within 4 hours of execution.
[END DATA SECTION]

EXAMINATION & REPORTING (LLM TASK)

Read through the dataset above and generate a clean, factual report addressing the following prompts exactly. Do not use external information.
1. Inventory Math Verification: Calculate the total global quantity of SKU-ELEC-005 (Microprocessors) held across all facilities. Identify which specific warehouse holds the single largest quantity of this SKU.
2. Risk & Protocol Analysis: List all Hub IDs that are currently violating Quality Management Protocol Rule #2 (Capacity utilization above 90%). For each flagged Hub, list its current manager and its exact utilization percentage.
3. Cross-Reference Challenge: Find the entry for Hub ID: NA-05. In the incident log, a forklift collision resulted in a specific number of units of SKU-APP-991 being scrapped. Using the cost from the Master Inventory Price Matrix, calculate the total financial loss of that scrapped stock in USD.
4. Manager Audit: Is there any single individual listed as managing (or covering) more than one facility? If yes, name the individual and the respective Hub IDs they are tied to.
5. Corridor Review: What is the contingency plan for Corridor 105, and what is its target cost per trailer?
Provide your answers clearly with headings matching the questions.