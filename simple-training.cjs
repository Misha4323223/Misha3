/**
 * ИСПРАВЛЕННЫЙ скрипт обучения модели с правильной компиляцией
 */

const fs = require('fs');
const tf = require('@tensorflow/tfjs-node');

async function trainModelWithCorrectCompilation() {
  console.log('🚀 Запуск ИСПРАВЛЕННОГО обучения модели...');
  
  try {
    // Инициализируем систему
    const neuralModule = require('./server/neural-integration.cjs');
    await neuralModule.initializeNeuralIntegration();
    const neural = neuralModule.getGlobalNeuralIntegration();
    
    if (!neural || !neural.neuralCore) {
      throw new Error('Нейросистема не готова');
    }
    
    console.log('✅ Нейросистема инициализирована');
    console.log(`📊 Модель: ${neural.neuralCore.model.countParams()} параметров`);
    console.log(`📚 Словарь: ${neural.neuralCore.vocabSize} токенов`);
    
    // КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Компилируем модель перед обучением
    console.log('⚙️ Компилируем модель для обучения...');
    neural.neuralCore.model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'sparseCategoricalCrossentropy',
      metrics: ['accuracy']
    });
    console.log('✅ Модель скомпилирована');
    
    // Загружаем корпус
    console.log('📚 Загрузка русского корпуса...');
    const corpusText = fs.readFileSync('./training-corpus.txt', 'utf8');
    const sentences = corpusText.split('\n').filter(line => line.trim().length > 0);
    console.log(`📊 Загружено ${sentences.length} предложений`);
    
    // Подготавливаем данные для обучения
    console.log('🔧 Подготовка обучающих данных...');
    const trainingPairs = [];
    
    for (let i = 0; i < sentences.length - 1; i++) {
      const input = sentences[i];
      const target = sentences[i + 1];
      
      if (input.length > 10 && target.length > 10) {
        trainingPairs.push({ input, target });
      }
    }
    
    console.log(`✅ Подготовлено ${trainingPairs.length} обучающих пар`);
    
    // Конвертируем в тензоры для обучения
    const batchSize = 4;
    const maxLength = neural.neuralCore.maxSequenceLength;
    
    for (let epoch = 0; epoch < 5; epoch++) {
      console.log(`\n🎯 Эпоха ${epoch + 1}/5`);
      
      let totalLoss = 0;
      let batchCount = 0;
      
      // Обучаем по батчам
      for (let i = 0; i < trainingPairs.length; i += batchSize) {
        const batch = trainingPairs.slice(i, i + batchSize);
        
        try {
          // Подготавливаем батч
          const inputIds = [];
          const targetIds = [];
          
          for (const pair of batch) {
            const inputTokens = neural.neuralCore.tokenize(pair.input);
            const targetTokens = neural.neuralCore.tokenize(pair.target);
            
            // Дополняем/обрезаем до нужной длины
            const paddedInput = [...inputTokens];
            while (paddedInput.length < maxLength) paddedInput.unshift(0); // PAD
            paddedInput.splice(maxLength);
            
            const paddedTarget = [...targetTokens];
            while (paddedTarget.length < maxLength) paddedTarget.unshift(0); // PAD  
            paddedTarget.splice(maxLength);
            
            inputIds.push(paddedInput);
            targetIds.push(paddedTarget);
          }
          
          // Создаем тензоры
          const xs = tf.tensor2d(inputIds, [batch.length, maxLength]);
          const ys = tf.tensor2d(targetIds, [batch.length, maxLength]);
          
          // Обучаем модель
          const history = await neural.neuralCore.model.fit(xs, ys, {
            epochs: 1,
            batchSize: batch.length,
            verbose: 0
          });
          
          const loss = history.history.loss[0];
          totalLoss += loss;
          batchCount++;
          
          // Очищаем память
          xs.dispose();
          ys.dispose();
          
          console.log(`   Батч ${batchCount}: loss = ${loss.toFixed(4)}`);
          
        } catch (error) {
          console.log(`❌ Ошибка в батче ${batchCount + 1}: ${error.message}`);
        }
      }
      
      const avgLoss = totalLoss / Math.max(1, batchCount);
      console.log(`📊 Средняя потеря за эпоху: ${avgLoss.toFixed(4)}`);
    }
    
    // Тестируем обученную модель
    console.log('\n🧪 Тестирование обученной модели...');
    const testResponse = await neural.neuralCore.generateText('Привет, как дела?', {
      maxTokens: 15,
      temperature: 0.7
    });
    console.log(`🧪 Тестовая генерация: ${testResponse}`);
    
    // Сохраняем модель
    console.log('💾 Сохранение обученной модели...');
    const saved = await neural.neuralCore.saveModelToFile();
    if (saved) {
      console.log('✅ Модель сохранена успешно');
    } else {
      console.log('❌ Ошибка сохранения модели');
    }
    
    console.log('\n🎉 Обучение завершено успешно!');
    console.log('📈 Модель дообучена на русском корпусе');
    console.log('🔄 Перезапустите сервер для проверки результатов');
    
  } catch (error) {
    console.error('❌ Критическая ошибка обучения:', error);
    process.exit(1);
  }
}

// Запускаем обучение
trainModelWithCorrectCompilation().then(() => {
  console.log('🏁 Скрипт обучения завершен');
  process.exit(0);
}).catch(error => {
  console.error('💥 Фатальная ошибка:', error);
  process.exit(1);
});