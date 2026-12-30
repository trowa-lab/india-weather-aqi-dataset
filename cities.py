"""Curated list of major Indian cities across states and union territories."""

INDIAN_CITIES = [
    # North India
    {"city": "New Delhi", "state": "Delhi", "region": "North", "lat": 28.6139, "lon": 77.2090},
    {"city": "Gurugram", "state": "Haryana", "region": "North", "lat": 28.4595, "lon": 77.0266},
    {"city": "Faridabad", "state": "Haryana", "region": "North", "lat": 28.4089, "lon": 77.3178},
    {"city": "Noida", "state": "Uttar Pradesh", "region": "North", "lat": 28.5355, "lon": 77.3910},
    {"city": "Ghaziabad", "state": "Uttar Pradesh", "region": "North", "lat": 28.6692, "lon": 77.4538},
    {"city": "Lucknow", "state": "Uttar Pradesh", "region": "North", "lat": 26.8467, "lon": 80.9462},
    {"city": "Kanpur", "state": "Uttar Pradesh", "region": "North", "lat": 26.4499, "lon": 80.3319},
    {"city": "Varanasi", "state": "Uttar Pradesh", "region": "North", "lat": 25.3176, "lon": 82.9739},
    {"city": "Agra", "state": "Uttar Pradesh", "region": "North", "lat": 27.1767, "lon": 78.0081},
    {"city": "Jaipur", "state": "Rajasthan", "region": "North", "lat": 26.9124, "lon": 75.7873},
    {"city": "Jodhpur", "state": "Rajasthan", "region": "North", "lat": 26.2389, "lon": 73.0243},
    {"city": "Udaipur", "state": "Rajasthan", "region": "North", "lat": 24.5854, "lon": 73.7125},
    {"city": "Chandigarh", "state": "Chandigarh", "region": "North", "lat": 30.7333, "lon": 76.7794},
    {"city": "Amritsar", "state": "Punjab", "region": "North", "lat": 31.6340, "lon": 74.8723},
    {"city": "Ludhiana", "state": "Punjab", "region": "North", "lat": 30.9010, "lon": 75.8573},
    {"city": "Dehradun", "state": "Uttarakhand", "region": "North", "lat": 30.3165, "lon": 78.0322},
    {"city": "Shimla", "state": "Himachal Pradesh", "region": "North", "lat": 31.1048, "lon": 77.1734},
    {"city": "Srinagar", "state": "Jammu & Kashmir", "region": "North", "lat": 34.0837, "lon": 74.7973},
    {"city": "Jammu", "state": "Jammu & Kashmir", "region": "North", "lat": 32.7266, "lon": 74.8570},

    # West India
    {"city": "Mumbai", "state": "Maharashtra", "region": "West", "lat": 19.0760, "lon": 72.8777},
    {"city": "Pune", "state": "Maharashtra", "region": "West", "lat": 18.5204, "lon": 73.8567},
    {"city": "Nagpur", "state": "Maharashtra", "region": "West", "lat": 21.1458, "lon": 79.0882},
    {"city": "Nashik", "state": "Maharashtra", "region": "West", "lat": 19.9975, "lon": 73.7898},
    {"city": "Thane", "state": "Maharashtra", "region": "West", "lat": 19.2183, "lon": 72.9781},
    {"city": "Ahmedabad", "state": "Gujarat", "region": "West", "lat": 23.0225, "lon": 72.5714},
    {"city": "Surat", "state": "Gujarat", "region": "West", "lat": 21.1702, "lon": 72.8311},
    {"city": "Vadodara", "state": "Gujarat", "region": "West", "lat": 22.3072, "lon": 73.1812},
    {"city": "Rajkot", "state": "Gujarat", "region": "West", "lat": 22.3039, "lon": 70.8022},
    {"city": "Panaji", "state": "Goa", "region": "West", "lat": 15.4909, "lon": 73.8278},

    # Central India
    {"city": "Bhopal", "state": "Madhya Pradesh", "region": "Central", "lat": 23.2599, "lon": 77.4126},
    {"city": "Indore", "state": "Madhya Pradesh", "region": "Central", "lat": 22.7196, "lon": 75.8577},
    {"city": "Gwalior", "state": "Madhya Pradesh", "region": "Central", "lat": 26.2183, "lon": 78.1828},
    {"city": "Raipur", "state": "Chhattisgarh", "region": "Central", "lat": 21.2514, "lon": 81.6296},

    # East India
    {"city": "Kolkata", "state": "West Bengal", "region": "East", "lat": 22.5726, "lon": 88.3639},
    {"city": "Howrah", "state": "West Bengal", "region": "East", "lat": 22.5958, "lon": 88.2636},
    {"city": "Patna", "state": "Bihar", "region": "East", "lat": 25.5941, "lon": 85.1376},
    {"city": "Ranchi", "state": "Jharkhand", "region": "East", "lat": 23.3441, "lon": 85.3096},
    {"city": "Bhubaneswar", "state": "Odisha", "region": "East", "lat": 20.2961, "lon": 85.8245},
    {"city": "Cuttack", "state": "Odisha", "region": "East", "lat": 20.4625, "lon": 85.8830},

    # Northeast India
    {"city": "Guwahati", "state": "Assam", "region": "Northeast", "lat": 26.1445, "lon": 91.7362},
    {"city": "Shillong", "state": "Meghalaya", "region": "Northeast", "lat": 25.5788, "lon": 91.8933},
    {"city": "Imphal", "state": "Manipur", "region": "Northeast", "lat": 24.8170, "lon": 93.9368},
    {"city": "Agartala", "state": "Tripura", "region": "Northeast", "lat": 23.8315, "lon": 91.2868},
    {"city": "Gangtok", "state": "Sikkim", "region": "Northeast", "lat": 27.3314, "lon": 88.6138},

    # South India
    {"city": "Bengaluru", "state": "Karnataka", "region": "South", "lat": 12.9716, "lon": 77.5946},
    {"city": "Mysuru", "state": "Karnataka", "region": "South", "lat": 12.2958, "lon": 76.6394},
    {"city": "Mangaluru", "state": "Karnataka", "region": "South", "lat": 12.9141, "lon": 74.8560},
    {"city": "Chennai", "state": "Tamil Nadu", "region": "South", "lat": 13.0827, "lon": 80.2707},
    {"city": "Coimbatore", "state": "Tamil Nadu", "region": "South", "lat": 11.0168, "lon": 76.9558},
    {"city": "Madurai", "state": "Tamil Nadu", "region": "South", "lat": 9.9252, "lon": 78.1198},
    {"city": "Hyderabad", "state": "Telangana", "region": "South", "lat": 17.3850, "lon": 78.4867},
    {"city": "Visakhapatnam", "state": "Andhra Pradesh", "region": "South", "lat": 17.6868, "lon": 83.2185},
    {"city": "Vijayawada", "state": "Andhra Pradesh", "region": "South", "lat": 16.5062, "lon": 80.6480},
    {"city": "Thiruvananthapuram", "state": "Kerala", "region": "South", "lat": 8.5241, "lon": 76.9366},
    {"city": "Kochi", "state": "Kerala", "region": "South", "lat": 9.9312, "lon": 76.2673},
    {"city": "Puducherry", "state": "Puducherry", "region": "South", "lat": 11.9416, "lon": 79.8083},
]
