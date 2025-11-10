// Load sample data into the form
function loadSampleData() {
    // Create a custom dialog for sample selection
    const scenarios = [
        '🟢 BOTH LOW RISK (Safe Desert Area)',
        '🔴 BOTH HIGH RISK (Steep Coastal Hills)',
        '🟡 HIGH FLOOD, LOW LANDSLIDE (Chennai-like)',
        '🟠 LOW FLOOD, HIGH LANDSLIDE (Mountain Village)'
    ];
    
    let choice = prompt(
        'Choose sample scenario:\n\n' +
        '1 - ' + scenarios[0] + '\n' +
        '2 - ' + scenarios[1] + '\n' +
        '3 - ' + scenarios[2] + '\n' +
        '4 - ' + scenarios[3] + '\n\n' +
        'Enter 1, 2, 3, or 4:'
    );
    
    let sampleData;
    let scenarioName;
    
    switch(choice) {
        case '1':
            // BOTH LOW RISK - Safe desert/plateau area
            sampleData = {
                rainfall: 80,        // Very low rainfall
                temperature: 30,
                humidity: 40,        // Dry climate
                soilMoisture: 0.2,   // Low soil moisture
                slope: 5,            // Gentle slope (no landslide risk)
                elevation: 500,      // Elevated plateau (good drainage)
                riverDistance: 20.0, // Far from rivers
                vegetation: 0.2,     // Sparse vegetation
                population: 500,     // Low population
                floods: 0,           // No flood history
                landslides: 0,       // No landslide history
                soilType: 'Sandy',   // Well-draining soil
                landUse: 'Agriculture'
            };
            scenarioName = scenarios[0];
            break;
            
        case '2':
            // BOTH HIGH RISK - Steep coastal hills with heavy rain
            sampleData = {
                rainfall: 450,       // Very heavy rainfall
                temperature: 28,
                humidity: 90,        // High humidity
                soilMoisture: 0.9,   // Saturated soil
                slope: 45,           // Very steep slope
                elevation: 80,       // Low coastal elevation
                riverDistance: 1.0,  // Very close to river
                vegetation: 0.4,     // Moderate vegetation
                population: 6000,    // High population
                floods: 4,           // High flood history
                landslides: 3,       // High landslide history
                soilType: 'Clay',    // Unstable clay soil
                landUse: 'Urban'
            };
            scenarioName = scenarios[1];
            break;
            
        case '3':
            // HIGH FLOOD, LOW LANDSLIDE - Chennai-like coastal city
            sampleData = {
                rainfall: 350,
                temperature: 32,
                humidity: 80,
                soilMoisture: 0.7,
                slope: 2,            // Very flat
                elevation: 15,       // Sea level
                riverDistance: 5.0,
                vegetation: 0.3,
                population: 8000,    // High urban density
                floods: 3,           // Flood history
                landslides: 0,       // No landslides in flat areas
                soilType: 'Clay',
                landUse: 'Urban'
            };
            scenarioName = scenarios[2];
            break;
            
        case '4':
            // LOW FLOOD, HIGH LANDSLIDE - Mountain village
            sampleData = {
                rainfall: 280,
                temperature: 22,
                humidity: 70,
                soilMoisture: 0.5,
                slope: 40,           // Steep slope
                elevation: 1200,     // High elevation (good drainage)
                riverDistance: 8.0,  // Moderate distance from river
                vegetation: 0.8,     // Dense forest
                population: 800,     // Small village
                floods: 0,           // No flood history (good drainage)
                landslides: 2,       // Landslide history
                soilType: 'Clay',
                landUse: 'Forest'
            };
            scenarioName = scenarios[3];
            break;
            
        default:
            showNotification('❌ Invalid choice. Please enter 1, 2, 3, or 4.', 'error');
            return;
    }

    // Populate all form fields
    Object.keys(sampleData).forEach(key => {
        const element = document.getElementById(key);
        if (element) {
            element.value = sampleData[key];
        }
    });

    showNotification(`✅ ${scenarioName} data loaded!`, 'success');
}

// Predict risk based on form data
function predictRisk() {
    try {
        // Get all form values
        const formData = getFormData();
        
        // Validate form data
        if (!validateFormData(formData)) {
            return;
        }

        // Apply prediction logic (simplified rule-based system)
        const predictions = calculateRisk(formData);
        
        // Display results
        displayResults(predictions);
        
        // Show results card
        document.getElementById('resultsCard').style.display = 'block';
        document.getElementById('resultsCard').scrollIntoView({ behavior: 'smooth' });
        
        // Show success notification
        const floodText = predictions.flood ? '🚨 HIGH RISK' : '✅ LOW RISK';
        const landslideText = predictions.landslide ? '🚨 HIGH RISK' : '✅ LOW RISK';
        showNotification(`Prediction Complete!\n🌊 Flood: ${floodText}\n🏔️ Landslide: ${landslideText}`, 'success');
        
    } catch (error) {
        showNotification('❌ Error during prediction: ' + error.message, 'error');
    }
}

// Get form data
function getFormData() {
    return {
        rainfall: parseFloat(document.getElementById('rainfall').value),
        temperature: parseFloat(document.getElementById('temperature').value),
        humidity: parseFloat(document.getElementById('humidity').value),
        soilMoisture: parseFloat(document.getElementById('soilMoisture').value),
        slope: parseFloat(document.getElementById('slope').value),
        elevation: parseFloat(document.getElementById('elevation').value),
        riverDistance: parseFloat(document.getElementById('riverDistance').value),
        vegetation: parseFloat(document.getElementById('vegetation').value),
        population: parseFloat(document.getElementById('population').value),
        floods: parseInt(document.getElementById('floods').value),
        landslides: parseInt(document.getElementById('landslides').value),
        soilType: document.getElementById('soilType').value,
        landUse: document.getElementById('landUse').value
    };
}

// Validate form data
function validateFormData(data) {
    const requiredFields = [
        'rainfall', 'temperature', 'humidity', 'soilMoisture', 'slope',
        'elevation', 'riverDistance', 'vegetation', 'population', 'floods',
        'landslides', 'soilType', 'landUse'
    ];

    for (let field of requiredFields) {
        if (data[field] === '' || data[field] === null || data[field] === undefined) {
            showNotification(`❌ Please fill in all fields. Missing: ${field}`, 'error');
            return false;
        }
    }

    // Validate numeric ranges
    const validations = [
        { field: 'rainfall', min: 50, max: 500 },
        { field: 'temperature', min: 10, max: 40 },
        { field: 'humidity', min: 30, max: 100 },
        { field: 'soilMoisture', min: 0.1, max: 1.0 },
        { field: 'slope', min: 0, max: 60 },
        { field: 'elevation', min: 50, max: 3000 },
        { field: 'riverDistance', min: 0.1, max: 50 },
        { field: 'vegetation', min: 0, max: 1 },
        { field: 'population', min: 50, max: 10000 },
        { field: 'floods', min: 0, max: 5 },
        { field: 'landslides', min: 0, max: 5 }
    ];

    for (let validation of validations) {
        const value = data[validation.field];
        if (value < validation.min || value > validation.max) {
            showNotification(`❌ ${validation.field} must be between ${validation.min} and ${validation.max}`, 'error');
            return false;
        }
    }

    return true;
}

// Calculate risk using realistic geographical rules
function calculateRisk(data) {
    // Flood risk calculation - considers flat areas, coastal regions, urban drainage
    const floodRisk = (
        // High rainfall + low elevation (coastal/flat areas like Chennai)
        data.rainfall > 300 && data.elevation < 100
    ) || (
        // Heavy rainfall + close to river + poor drainage
        data.rainfall > 250 && data.riverDistance < 3 && data.soilMoisture > 0.6
    ) || (
        // Urban flooding - high population density + heavy rain
        data.rainfall > 200 && data.population > 5000 && data.landUse === 'Urban'
    ) || (
        // Historical flood pattern
        data.floods > 2 && data.rainfall > 150
    );

    // Landslide risk calculation - REQUIRES significant slope (NO landslides in flat areas)
    const landslideRisk = data.slope > 15 && (  // Minimum slope threshold
        (
            data.slope > 30 && 
            data.rainfall > 250 && 
            data.landslides > 0
        ) || (
            data.slope > 25 && 
            data.rainfall > 300 && 
            data.soilType === 'Clay'  // Clay soil is unstable on slopes
        ) || (
            data.slope > 35 && 
            data.rainfall > 200  // Steep slopes with moderate rain
        )
    );

    return {
        flood: floodRisk,
        landslide: landslideRisk
    };
}

// Display results
function displayResults(predictions) {
    const floodElement = document.getElementById('floodResult');
    const landslideElement = document.getElementById('landslideResult');

    // Flood result
    const floodText = predictions.flood ? '🚨 HIGH RISK' : '✅ LOW RISK';
    const floodClass = predictions.flood ? 'result-value high-risk' : 'result-value low-risk';
    
    floodElement.textContent = floodText;
    floodElement.className = floodClass;

    // Landslide result
    const landslideText = predictions.landslide ? '🚨 HIGH RISK' : '✅ LOW RISK';
    const landslideClass = predictions.landslide ? 'result-value high-risk' : 'result-value low-risk';
    
    landslideElement.textContent = landslideText;
    landslideElement.className = landslideClass;
}

// Show notification
function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: ${type === 'success' ? '#10b981' : type === 'error' ? '#ef4444' : '#3b82f6'};
        color: white;
        padding: 15px 20px;
        border-radius: 10px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.2);
        z-index: 1000;
        max-width: 300px;
        font-weight: 600;
        animation: slideInRight 0.3s ease-out;
    `;
    
    notification.textContent = message;
    document.body.appendChild(notification);

    // Remove notification after 4 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOutRight 0.3s ease-out';
        setTimeout(() => {
            document.body.removeChild(notification);
        }, 300);
    }, 4000);
}

// Add CSS animations for notifications
const style = document.createElement('style');
style.textContent = `
    @keyframes slideInRight {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOutRight {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(100%);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);

// Add form validation on input
document.addEventListener('DOMContentLoaded', function() {
    const inputs = document.querySelectorAll('input, select');
    inputs.forEach(input => {
        input.addEventListener('input', function() {
            if (this.checkValidity()) {
                this.style.borderColor = '#10b981';
            } else {
                this.style.borderColor = '#ef4444';
            }
        });
    });
});