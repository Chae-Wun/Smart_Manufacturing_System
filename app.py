#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import pandas as pd
from pyomo.environ import *
import plotly.graph_objects as go

# 웹앱 레이아웃
st.set_page_config(layout = "wide", page_title = "Smart Manufacturing System")
st.title("원예장비 제조업체 총괄생산계획 수립 시스템")
st.markdown("강의록 속 Pyomo 모델을 기반으로 총괄생산계획 수립")

# 파라미터 
with st.sidebar:
    st.header("비용 및 운영 파라미터")
    hire_cost = st.number_input("고용비용 (HI)", value=300)
    fire_cost = st.number_input("해고비용 (F)", value=500)
    holding_cost = st.number_input("재고유지비 (HO)", value=2)
    backlog_cost = st.number_input("부재고비용 (B)", value=5)
    material_cost = st.number_input("재료비 (M)", value=10)
    sub_cost = st.number_input("하청비용 (S)", value=30)
    reg_wage = st.number_input("정규임금 (W)", value=640) # 8시간 * 20일 * 4천원
    ovt_wage = st.number_input("초과임금 (O)", value=6)
    
    st.divider()
    st.header("초기 상태 설정")
    init_w = st.number_input("초기 근로자수", value=80)
    init_i = st.number_input("초기 재고량", value=1000)
    target_i = st.number_input("최종 목표 재고", value=500)

# 수요 데이터
st.subheader("월별 수요 예측 데이터")
default_demand = [1600, 3000, 3200, 3800, 2200, 2200]
df_input = pd.DataFrame({"월": [f"{i}월" for i in range(1,7)], "수요": default_demand})
edited_df = st.data_editor(df_input, num_rows = "dynamic", use_container_width=True)
demand = edited_df["수요"].tolist()

# Pyomo 최적화 모델 함수 
def setup_model(demand_list):
    model = ConcreteModel()
    T = range(1, len(demand_list) + 1)
    
    # 결정변수
    model.W = Var(range(0, len(demand_list) + 1), domain = NonNegativeReals) # 근로자
    model.H = Var(T, domain=NonNegativeReals) # 고용
    model.L = Var(T, domain=NonNegativeReals) # 해고
    model.P = Var(T, domain=NonNegativeReals) # 생산량
    model.I = Var(range(0, len(demand_list) + 1), domain=NonNegativeReals) # 재고
    model.S = Var(range(0, len(demand_list) + 1), domain=NonNegativeReals) # 부재고
    model.C = Var(T, domain=NonNegativeReals) # 외주
    model.O = Var(T, domain=NonNegativeReals) # 잔업시간
    
    # 목적함수 : 총 비용 최소화
    model.Cost = Objective(expr=sum(
        reg_wage * model.W[t] + ovt_wage * model.O[t] + hire_cost * model.H[t] + 
        fire_cost * model.L[t] + holding_cost * model.I[t] + backlog_cost * model.S[t] + 
        material_cost * model.P[t] + sub_cost * model.C[t] for t in T), sense=minimize)
    
    # 제약조건
    model.cons = ConstraintList()
    model.W[0].fix(init_w)
    model.I[0].fix(init_i)
    model.S[0].fix(0)
    
    for t in T:
        model.cons.add(model.W[t] == model.W[t-1] + model.H[t] - model.L[t]) # 인력 균형
        model.cons.add(model.P[t] <= 40 * model.W[t] + 0.25 * model.O[t])   # 생산 가능량
        model.cons.add(model.I[t] == model.I[t-1] + model.P[t] + model.C[t] - demand_list[t-1] - model.S[t-1] + model.S[t]) # 재고 균형
        model.cons.add(model.O[t] <= 10 * model.W[t]) # 잔업 제한

    model.cons.add(model.I[len(demand_list)] >= target_i) # 기말 재고
    model.cons.add(model.S[len(demand_list)] == 0)      # 기말 부재고 0
    
    return model

# 실행 및 시각화
if st.button("최적 생산계획 수립 시작"):
    model = setup_model(demand)
    solver = SolverFactory('glpk')
    results = solver.solve(model)
    
    if results.solver.status == SolverStatus.ok:
        st.success(f"최적화 성공! 총 비용: {value(model.Cost):,.0f} 원")
        
        # 데이터 정리
        T_range = range(1, len(demand) + 1)
        res_data = {
            "월": [f"{t}월" for t in T_range],
            "수요": demand,
            "생산량(P)": [value(model.P[t]) for t in T_range],
            "재고(I)": [value(model.I[t]) for t in T_range],
            "부재고(S)": [value(model.S[t]) for t in T_range],
            "인원(W)": [value(model.W[t]) for t in T_range],
            "외주(C)": [value(model.C[t]) for t in T_range]
        }
        df_res = pd.DataFrame(res_data)
        
        # 대시보드 시각화
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 생산 및 재고 추이")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_res["월"], y=df_res["수요"], name="수요", line=dict(dash='dash', color='gray')))
            fig.add_trace(go.Bar(x=df_res["월"], y=df_res["생산량(P)"], name="생산량", marker_color='blue'))
            fig.add_trace(go.Scatter(x=df_res["월"], y=df_res["재고(I)"], name="재고", mode='lines+markers', line=dict(color='green')))
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.subheader("👥 인력 현황")
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(x=df_res["월"], y=df_res["인원(W)"], name="근로자 수", marker_color='orange'))
            st.plotly_chart(fig2, use_container_width=True)
            
        st.dataframe(df_res.set_index("월"), use_container_width=True)
    else:
        st.error("최적해를 찾을 수 없습니다. 파라미터를 확인해주세요.")

