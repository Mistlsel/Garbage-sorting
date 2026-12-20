import os
import sys
import time
import streamlit as st
import pandas as pd
from PIL import Image

# 将项目根目录加入模块搜索路径，这样才能 import backend
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.predict import GarbagePredictor, CLASS_INFO

# 页面配置
st.set_page_config(page_title='智能垃圾分类助手', page_icon='♻️', layout='centered')


@st.cache_resource  # 缓存模型对象，避免每次刷新都重新加载权重
def load_model():
    return GarbagePredictor()


predictor = load_model()

# ---------- 侧边栏 ----------
st.sidebar.title('♻️ 智能垃圾分类助手')
st.sidebar.info('本系统基于深度学习图像识别技术，帮助您快速判断生活物品的垃圾类别。')
st.sidebar.markdown('---')
st.sidebar.markdown('**支持的类别：**')
for key, info in CLASS_INFO.items():
    st.sidebar.markdown(f'- {info["name"]}（{info["type"]}）')

# ---------- 主界面 ----------
st.title('♻️ 智能垃圾分类助手')
st.write('请上传包含生活物品的图片，系统将为您识别物品类别并提供投放建议。')

# 1. 图片上传
uploaded_file = st.file_uploader('📤 上传图片 (JPG/PNG)', type=['jpg', 'jpeg', 'png', 'bmp'])

if uploaded_file is not None:
    # 打开并转为 RGB（兼容灰度图和透明 PNG）
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='您上传的图片', use_column_width=True)

    # 2. 识别按钮
    if st.button('🔍 开始识别', type='primary'):
        with st.spinner('模型正在分析图片...'):
            start_time = time.time()
            result = predictor.predict(image)  # 调用后端推理
            end_time = time.time()

        # 3. 展示结果
        st.success(f'✅ 识别完成！推理耗时: **{(end_time - start_time)*1000:.2f} ms**')

        col1, col2 = st.columns(2)
        with col1:
            st.metric(label='识别物品', value=result['info']['name'])
        with col2:
            st.metric(label='垃圾类别', value=result['info']['type'])

        st.info(f'**💡 投放提示：** {result["info"]["tip"]}')

        # 低置信度警告
        if result['confidence'] < 0.6:
            st.warning('⚠️ 当前识别置信度较低，建议在光线充足、背景简单的环境下重新拍摄。')

        # Top-3 概率分布图
        st.subheader('📊 预测概率分布 (Top-3)')
        chart_data = {CLASS_INFO[k]['name']: v for k, v in result['top3']}
        st.bar_chart(pd.DataFrame(chart_data, index=['概率']).T, color='#2ca02c')