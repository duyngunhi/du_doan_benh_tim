import 'package:flutter/material.dart';
import 'api_service.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Heart Prediction App',
      theme: ThemeData(primarySwatch: Colors.blue),
      home: const HeartInputForm(),
    );
  }
}

class HeartInputForm extends StatefulWidget {
  const HeartInputForm({super.key});

  @override
  State<HeartInputForm> createState() => _HeartInputFormState();
}

class _HeartInputFormState extends State<HeartInputForm> {
  final _formKey = GlobalKey<FormState>();

  // Controllers cho input
  final ageController = TextEditingController();
  final sexController = TextEditingController();
  final cpController = TextEditingController();
  final trestbpsController = TextEditingController();
  final cholController = TextEditingController();
  final fbsController = TextEditingController();
  final restecgController = TextEditingController();
  final thalachController = TextEditingController();
  final exangController = TextEditingController();
  final oldpeakController = TextEditingController();
  final slopeController = TextEditingController();
  final caController = TextEditingController();
  final thalController = TextEditingController();

  String result = "";
  Map<String, dynamic>? lastPrediction;

  // 🔹 Các options cho dropdown
  final Map<String, int> sexOptions = {"Nam": 1, "Nữ": 0};

  final Map<String, int> cpOptions = {
    "Đau thắt ngực điển hình": 1,
    "Đau thắt ngực không điển hình": 2,
    "Đau không liên quan tim": 3,
    "Không đau ngực": 4,
  };

  final Map<String, int> fbsOptions = {"Có (>120 mg/dl)": 1, "Không": 0};

  final Map<String, int> restecgOptions = {
    "Bình thường": 0,
    "Bất thường ST-T": 1,
    "Phì đại thất trái": 2,
  };

  final Map<String, int> exangOptions = {"Có": 1, "Không": 0};

  final Map<String, int> slopeOptions = {
    "Lên dốc": 1,
    "Bằng phẳng": 2,
    "Xuống dốc": 3,
  };

  final Map<String, int> caOptions = {
    "0 mạch": 0,
    "1 mạch": 1,
    "2 mạch": 2,
    "3 mạch": 3,
  };

  final Map<String, int> thalOptions = {
    "Bình thường": 3,
    "Khiếm khuyết cố định": 6,
    "Khiếm khuyết có thể hồi phục": 7,
  };

  Future<void> _predict() async {
    if (_formKey.currentState!.validate()) {
      final input = {
        "age": int.parse(ageController.text),
        "sex": int.parse(sexController.text),
        "cp": int.parse(cpController.text),
        "trestbps": int.parse(trestbpsController.text),
        "chol": int.parse(cholController.text),
        "fbs": int.parse(fbsController.text),
        "restecg": int.parse(restecgController.text),
        "thalach": int.parse(thalachController.text),
        "exang": int.parse(exangController.text),
        "oldpeak": double.parse(oldpeakController.text),
        "slope": int.parse(slopeController.text),
        "ca": int.parse(caController.text),
        "thal": int.parse(thalController.text),
      };

      try {
        final prediction = await ApiService.predict(input);
        setState(() {
          lastPrediction = {
            "input": input,
            "prediction": prediction["prediction"],
          };
          final ketQua = prediction["prediction"] == 1
              ? "Có bệnh"
              : "Không bệnh";
          result = "Kết quả: $ketQua";
        });
      } catch (e) {
        setState(() {
          result = "Lỗi: $e";
        });
      }
    }
  }

  Future<void> _sendFeedback(bool correct) async {
    if (lastPrediction == null) return;
    final feedback = {
      "input": lastPrediction!["input"],
      "prediction": lastPrediction!["prediction"],
      "correct": correct,
    };
    try {
      await ApiService.sendFeedback(feedback);
      setState(() {
        result = "Đã lưu phản hồi!";
      });
    } catch (e) {
      setState(() {
        result = "Lỗi khi gửi phản hồi: $e";
      });
    }
  }

  Widget _buildField(
    String label,
    TextEditingController controller, {
    String hint = "Enter number",
    Map<String, int>? options,
  }) {
    if (options == null) {
      // 🔹 TextField
      return TextFormField(
        controller: controller,
        decoration: InputDecoration(labelText: label, hintText: hint),
        keyboardType: TextInputType.number,
        validator: (v) => v == null || v.isEmpty ? "Required" : null,
      );
    } else {
      // 🔹 Dropdown
      return DropdownButtonFormField<int>(
        value: controller.text.isNotEmpty
            ? int.tryParse(controller.text)
            : null,
        decoration: InputDecoration(labelText: label),
        items: options.entries
            .map(
              (e) => DropdownMenuItem<int>(
                value: e.value,
                child: Text("${e.value} - ${e.key}"),
              ),
            )
            .toList(),
        onChanged: (v) {
          if (v != null) controller.text = v.toString();
        },
        validator: (v) => v == null ? "Required" : null,
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("Dự đoán bệnh tim")),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Form(
          key: _formKey,
          child: Column(
            children: [
              _buildField("Tuổi", ageController),
              _buildField("Giới tính", sexController, options: sexOptions),
              _buildField(
                "Loại đau ngực (cp)",
                cpController,
                options: cpOptions,
              ),
              _buildField("Huyết áp khi nghỉ (trestbps)", trestbpsController),
              _buildField("Cholesterol (chol)", cholController),
              _buildField(
                "Đường huyết khi đói (fbs)",
                fbsController,
                options: fbsOptions,
              ),
              _buildField(
                "Điện tâm đồ khi nghỉ (restecg)",
                restecgController,
                options: restecgOptions,
              ),
              _buildField("Nhịp tim tối đa (thalach)", thalachController),
              _buildField(
                "Đau ngực do gắng sức (exang)",
                exangController,
                options: exangOptions,
              ),
              _buildField("Oldpeak", oldpeakController, hint: "Enter float"),
              _buildField(
                "Độ dốc ST (slope)",
                slopeController,
                options: slopeOptions,
              ),
              _buildField("Số mạch máu (ca)", caController, options: caOptions),
              _buildField(
                "Thalassemia (thal)",
                thalController,
                options: thalOptions,
              ),
              const SizedBox(height: 20),
              ElevatedButton(onPressed: _predict, child: const Text("Dự đoán")),
              const SizedBox(height: 10),
              if (lastPrediction != null)
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceAround,
                  children: [
                    ElevatedButton(
                      onPressed: () => _sendFeedback(true),
                      child: const Text("Đúng"),
                    ),
                    ElevatedButton(
                      onPressed: () => _sendFeedback(false),
                      child: const Text("Sai"),
                    ),
                  ],
                ),
              const SizedBox(height: 20),
              Text(result, style: const TextStyle(fontSize: 16)),
            ],
          ),
        ),
      ),
    );
  }
}
