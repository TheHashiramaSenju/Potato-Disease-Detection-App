import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;
import 'dart:convert';
import 'package:http_parser/http_parser.dart';

void main() => runApp(PlantDiseaseApp());

class PlantDiseaseApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Plant Disease Detector',
      theme: ThemeData(primarySwatch: Colors.green),
      home: PredictionScreen(),
    );
  }
}

class PredictionScreen extends StatefulWidget {
  @override
  _PredictionScreenState createState() => _PredictionScreenState();
}

class _PredictionScreenState extends State<PredictionScreen> {
  File? _image;
  bool _loading = false;
  Map<String, dynamic>? _result;
  
  final String apiUrl = "https://plant-disease-api-kyzwxuqacq-el.a.run.app/predict";
  
  Future<void> _pickImage(ImageSource source) async {
    final picker = ImagePicker();
    final pickedFile = await picker.pickImage(source: source);
    
    if (pickedFile != null) {
      setState(() {
        _image = File(pickedFile.path);
        _result = null;
      });
    }
  }
  
  Future<void> _uploadImage() async {
    if (_image == null) return;
    
    setState(() => _loading = true);
    
    try {
      print('API URL: $apiUrl');
      print('Image path: ${_image!.path}');
      
      var request = http.MultipartRequest('POST', Uri.parse(apiUrl));
      
      // Determine content type from file extension
      String contentType = 'image/jpeg';
      if (_image!.path.toLowerCase().endsWith('.png')) {
        contentType = 'image/png';
      } else if (_image!.path.toLowerCase().endsWith('.jpg') || 
                 _image!.path.toLowerCase().endsWith('.jpeg')) {
        contentType = 'image/jpeg';
      }
      
      var multipartFile = await http.MultipartFile.fromPath(
        'file',
        _image!.path,
        contentType: MediaType.parse(contentType),
      );
      
      print('File size: ${multipartFile.length} bytes');
      print('Content type: ${multipartFile.contentType}');
      request.files.add(multipartFile);
      
      print('Sending request...');
      var streamedResponse = await request.send();
      var response = await http.Response.fromStream(streamedResponse);
      
      print('Status code: ${response.statusCode}');
      print('Response body: ${response.body}');

      if (response.statusCode == 200) {
        setState(() {
          _result = json.decode(response.body);
          _loading = false;
        });
        print('SUCCESS! Prediction: ${_result!['prediction']}');
      } else {
        throw Exception('API Error ${response.statusCode}: ${response.body}');
      }
    } catch (e) {
      print('EXCEPTION: $e');
      setState(() => _loading = false);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Error: ${e.toString()}'),
          duration: Duration(seconds: 10),
        )
      );
    }
  }
  
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text('Plant Disease Detector')),
      body: SingleChildScrollView(
        padding: EdgeInsets.all(16),
        child: Column(
          children: [
            Container(
              height: 300,
              width: double.infinity,
              decoration: BoxDecoration(
                color: Colors.grey[200],
                borderRadius: BorderRadius.circular(12),
              ),
              child: _image != null
                  ? ClipRRect(
                      borderRadius: BorderRadius.circular(12),
                      child: Image.file(_image!, fit: BoxFit.cover),
                    )
                  : Center(
                      child: Icon(Icons.image, size: 80, color: Colors.grey),
                    ),
            ),
            
            SizedBox(height: 20),
            
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceEvenly,
              children: [
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.camera),
                  icon: Icon(Icons.camera_alt),
                  label: Text('Camera'),
                  style: ElevatedButton.styleFrom(
                    padding: EdgeInsets.symmetric(horizontal: 24, vertical: 12)
                  ),
                ),
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.gallery),
                  icon: Icon(Icons.photo_library),
                  label: Text('Gallery'),
                  style: ElevatedButton.styleFrom(
                    padding: EdgeInsets.symmetric(horizontal: 24, vertical: 12)
                  ),
                ),
              ],
            ),
            
            SizedBox(height: 20),
            
            SizedBox(
              width: double.infinity,
              height: 50,
              child: ElevatedButton(
                onPressed: _image != null && !_loading ? _uploadImage : null,
                child: _loading
                    ? CircularProgressIndicator(color: Colors.white)
                    : Text(
                        'ANALYZE DISEASE',
                        style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)
                      ),
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.green,
                  foregroundColor: Colors.white,
                ),
              ),
            ),
            
            SizedBox(height: 24),
            
            if (_result != null) ...[
              Card(
                elevation: 4,
                child: Padding(
                  padding: EdgeInsets.all(20),
                  child: Column(
                    children: [
                      Icon(Icons.check_circle, color: Colors.green, size: 48),
                      SizedBox(height: 12),
                      Text(
                        'Diagnosis',
                        style: TextStyle(fontSize: 16, color: Colors.grey[600])
                      ),
                      SizedBox(height: 8),
                      Text(
                        _result!['prediction']
                            .toString()
                            .replaceAll('___', ' - ')
                            .replaceAll('_', ' '),
                        style: TextStyle(
                          fontSize: 24,
                          fontWeight: FontWeight.bold,
                          color: Colors.green[700]
                        ),
                        textAlign: TextAlign.center,
                      ),
                      SizedBox(height: 16),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceAround,
                        children: [
                          _buildStatItem(
                            'Confidence',
                            '${(_result!['confidence'] * 100).toStringAsFixed(1)}%'
                          ),
                          _buildStatItem(
                            'Time',
                            '${_result!['inference_time_seconds'].toStringAsFixed(3)}s'
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
  
  Widget _buildStatItem(String label, String value) {
    return Column(
      children: [
        Text(label, style: TextStyle(fontSize: 14, color: Colors.grey[600])),
        SizedBox(height: 4),
        Text(value, style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
      ],
    );
  }
}
