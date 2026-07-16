import streamlit as st
import pandas as pd
import plotly.express as px
import itertools
import math
import datetime
import graphviz

# ==========================================
# 1. BACKEND: CLASSICAL PLANNING & DECISION LOGIC
# ==========================================

class Device:
    def __init__(self, name, priority, init_battery, charge_rate, drain_rate):
        self.name = name
        self.priority = priority 
        self.battery = init_battery
        self.charge_rate = charge_rate
        self.drain_rate = drain_rate

class PlanningSystem:
    def __init__(self, devices, max_charge_slots, horizon, p_success=0.9, switch_penalty=5):
        self.devices = devices
        self.max_charge_slots = max_charge_slots
        self.horizon = horizon
        self.p_success = p_success
        self.switch_penalty = switch_penalty
        self.num_devices = len(devices)

    def get_possible_actions(self):
        actions = []
        device_indices = list(range(self.num_devices))
        for i in range(self.max_charge_slots + 1):
            actions.extend(list(itertools.combinations(device_indices, i)))
        return actions

    def transition(self, state, action):
        new_state = list(state)
        for i, dev in enumerate(self.devices):
            if i in action:
                new_state[i] = min(100, new_state[i] + dev.charge_rate)
            else:
                new_state[i] = max(0, new_state[i] - dev.drain_rate)
        return tuple(new_state)

    def calculate_utility(self, plan_states, plan_actions):
        total_cost = 0
        total_reward = 0
        total_penalty = 0
        switching_actions = 0

        for i in range(1, len(plan_actions)):
            if set(plan_actions[i]) != set(plan_actions[i-1]):
                switching_actions += 1

        for t in range(1, len(plan_states)):
            state = plan_states[t]
            deficiency_cost = sum((100 - b) for b in state)
            total_cost += deficiency_cost
            
            for i, b in enumerate(state):
                priority = self.devices[i].priority
                if b > 80:
                    total_reward += (10 * priority)
                elif b < 20:
                    total_penalty += (20 * priority)
                if b == 0:
                    total_penalty += 100 

        total_cost += (switching_actions * self.switch_penalty)
        
        p_success_H = math.pow(self.p_success, self.horizon)
        p_failure_H = 1 - p_success_H

        eu = (p_success_H * total_reward) - (p_failure_H * total_penalty) - total_cost
        return eu, total_cost

    def forward_search(self):
        initial_state = tuple(d.battery for d in self.devices)
        actions = self.get_possible_actions()
        
        queue = [(initial_state, [initial_state], [])]
        best_plan = None
        max_eu = float('-inf')
        all_plans_data = []

        for step in range(self.horizon):
            next_queue = []
            for state, state_path, action_path in queue:
                for action in actions:
                    next_state = self.transition(state, action)
                    new_state_path = state_path + [next_state]
                    new_action_path = action_path + [action]
                    next_queue.append((next_state, new_state_path, new_action_path))
            queue = next_queue

        for _, state_path, action_path in queue:
            eu, cost = self.calculate_utility(state_path, action_path)
            all_plans_data.append({'states': state_path, 'actions': action_path, 'eu': eu})
            if eu > max_eu:
                max_eu = eu
                best_plan = {'states': state_path, 'actions': action_path, 'eu': eu, 'cost': cost}

        return best_plan, all_plans_data

    def generate_state_tree(self, max_depth=2, layout="Hierarchical (Top-Down)"):
        """Generates a Graphviz tree representing the state space, with color-coded nodes based on the action."""
        
        # Set engine based on user selection
        engine = 'dot' if layout == "Hierarchical (Top-Down)" else 'twopi'
        dot = graphviz.Digraph(format='svg', engine=engine)
        
        # Layout specific configurations
        if engine == 'dot':
            dot.attr(bgcolor='transparent', rankdir='TB', nodesep='0.15', ranksep='0.5', splines='polyline')
        else:
            dot.attr(bgcolor='transparent', overlap='false', ranksep='1.5', splines='true')
            
        dot.attr('node', shape='box', style='rounded,filled', fontcolor='#4A4A4A', fontname='Helvetica', 
                 fontsize='10', margin='0.05,0.05', height='0.2', color='#EBEBEB')
        dot.attr('edge', color='#AEC6CF', fontcolor='#5C6B73', fontsize='8', 
                 fontname='Helvetica', arrowsize='0.5', penwidth='1.2')

        initial_state = tuple(d.battery for d in self.devices)
        actions = self.get_possible_actions()
        
        # Define a beautiful extended pastel palette for the different actions
        pastel_palette = [
            '#FFB3BA', '#FFDFBA', '#FFFFBA', '#BAFFC9', '#BAE1FF', 
            '#E8BAFF', '#FFBAE8', '#E2F0CB', '#FFDAC1', '#CFCFC4'
        ]
        
        # Map each action to a specific color
        action_colors = {action: pastel_palette[i % len(pastel_palette)] for i, action in enumerate(actions)}
        
        node_counter = 0
        queue = [(initial_state, 0, str(node_counter))]
        
        # Root node (Special Color: Light Gray)
        dot.node(str(node_counter), f"Start\n[{','.join(map(str, initial_state))}]", fillcolor='#F0F0EE', style='filled,rounded')

        while queue:
            state, depth, parent_id = queue.pop(0)
            if depth >= max_depth:
                continue
                
            for action in actions:
                next_state = self.transition(state, action)
                node_counter += 1
                child_id = str(node_counter)
                
                # Assign the color based on the action taken to reach this node
                node_color = action_colors[action]
                
                state_str = ",".join(map(str, next_state))
                dot.node(child_id, f"[{state_str}]", fillcolor=node_color)
                
                if not action:
                    edge_label = "Idle"
                else:
                    edge_label = ",".join([f"D{i+1}" for i in action])
                
                dot.edge(parent_id, child_id, label=edge_label)
                queue.append((next_state, depth + 1, child_id))
                
        return dot, action_colors, actions


# ==========================================
# 2. FRONTEND: ELEGANT UI & VISUALIZATIONS
# ==========================================

st.set_page_config(page_title="Energy Manager Pro", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .stApp { background-color: #F9F9F6; color: #4A4A4A; font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; }
    [data-testid="stSidebar"] { background-color: #F0F0EE; border-right: 1px solid #E2E2E0; }
    div[data-testid="metric-container"] { background-color: #FFFFFF; border: 1px solid #EBEBEB; padding: 20px; border-radius: 15px; box-shadow: 0px 4px 15px rgba(0, 0, 0, 0.03); }
    h1, h2, h3 { color: #5C6B73; font-weight: 400; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: transparent; border-radius: 4px 4px 0px 0px; gap: 1px; padding-top: 10px; padding-bottom: 10px; color: #5C6B73; font-weight: bold;}
    .stTabs [aria-selected="true"] { color: #AEC6CF !important; border-bottom: 3px solid #AEC6CF !important; }
    </style>
""", unsafe_allow_html=True)

PASTEL_COLORS = ['#AEC6CF', '#F49AC2', '#77DD77', '#CFCFC4', '#B39EB5']
PASTEL_GREEN = '#B5EAD7'
PASTEL_RED = '#FFB7B2'

st.title("⚡ Intelligent Energy Management")
st.markdown("Optimize charging schedules using **Forward State-Space Search** and **Decision Networks** under uncertainty.")
st.divider()

st.sidebar.title("Configuration Panel")
st.sidebar.header("⚙️ System Parameters")
horizon = st.sidebar.slider("Planning Horizon (Steps)", 2, 8, 5)
max_slots = st.sidebar.number_input("Max Simultaneous Charging", 1, 5, 2)
p_success = st.sidebar.slider("Charging Success Prob (p)", 0.50, 1.00, 0.90, step=0.05)

st.sidebar.header("🔋 Device Settings")
devices = []
device_names = ["ICU Ventilator", "Patient Monitor", "Infusion Pump"]
default_batteries = [40, 60, 30]
default_priorities = [5, 3, 4]

for i in range(3):
    with st.sidebar.expander(f"Device {i+1}: {device_names[i]}", expanded=(i==0)):
        bat = st.slider(f"Initial Battery (%)", 0, 100, default_batteries[i], key=f"bat_{i}")
        pri = st.number_input(f"Priority (1-10)", 1, 10, default_priorities[i], key=f"pri_{i}")
        crate = st.number_input(f"Charge Rate", 5, 50, 25, key=f"crate_{i}")
        drate = st.number_input(f"Drain Rate", 5, 50, 10, key=f"drate_{i}")
        devices.append(Device(device_names[i], pri, bat, crate, drate))

if "run_simulation" not in st.session_state:
    st.session_state.run_simulation = False

if st.sidebar.button("🚀 Generate Optimal Schedule", type="primary", use_container_width=True):
    st.session_state.run_simulation = True

if not st.session_state.run_simulation:
    st.info("👈 Configure your devices in the sidebar and click **Generate Optimal Schedule** to start.")
    st.subheader("Current System State (T=0)")
    cols = st.columns(3)
    for i, dev in enumerate(devices):
        with cols[i]:
            st.metric(label=f"D{i+1}: {dev.name} (Priority {dev.priority})", value=f"{dev.battery}%")
            st.progress(dev.battery / 100.0)

else:
    with st.spinner("Executing Forward State-Space Search..."):
        planner = PlanningSystem(devices, max_slots, horizon, p_success)
        best_plan, all_plans = planner.forward_search()
        
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Executive Summary", "📈 Battery Analytics", "📋 Detailed Schedule", "🌳 State-Space Tree"])
    
    chart_layout = dict(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#5C6B73'), margin=dict(l=40, r=40, t=40, b=40))

    with tab1:
        st.subheader("Optimization Results")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Max Expected Utility", f"{best_plan['eu']:.2f}", delta="Optimal")
        col2.metric("Total Cost Evaluated", f"{best_plan['cost']:.2f}", delta_color="inverse")
        col3.metric("Plans Explored", f"{len(all_plans):,}")
        col4.metric("Failure Risk (1-p^H)", f"{(1 - (p_success**horizon))*100:.1f}%", delta_color="inverse")
        
        eu_values = sorted([p['eu'] for p in all_plans], reverse=True)
        fig_bar = px.area(x=range(len(eu_values)), y=eu_values, title="Expected Utility Distribution Across Explored State-Space", labels={"x": "Plan Rank", "y": "Expected Utility"}, color_discrete_sequence=['#B39EB5'])
        fig_bar.update_layout(**chart_layout)
        fig_bar.update_xaxes(showgrid=False)
        fig_bar.update_yaxes(gridcolor='#EBEBEB')
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab2:
        st.subheader("Device-wise Battery Stability")
        time_steps = list(range(horizon + 1))
        plot_data = {"Time Step": time_steps}
        for i, dev in enumerate(devices):
            plot_data[dev.name] = [state[i] for state in best_plan['states']]
        
        df_battery = pd.DataFrame(plot_data)
        fig_line = px.line(df_battery, x="Time Step", y=[d.name for d in devices], markers=True, title="Battery Evolution over Planning Horizon", color_discrete_sequence=PASTEL_COLORS)
        fig_line.add_hrect(y0=0, y1=20, line_width=0, fillcolor="#FFD1DC", opacity=0.3, annotation_text="Danger Zone")
        fig_line.update_layout(**chart_layout, yaxis_range=[0, 105], hovermode="x unified")
        fig_line.update_xaxes(showgrid=False, tickmode='linear')
        fig_line.update_yaxes(gridcolor='#EBEBEB')
        st.plotly_chart(fig_line, use_container_width=True)

    with tab3:
        st.subheader("Optimal Charging Action Plan")
        
        schedule_data = []
        base_time = datetime.datetime(2024, 1, 1, 0, 0)
        for t in range(horizon):
            start_t = base_time + datetime.timedelta(hours=t)
            end_t = base_time + datetime.timedelta(hours=t+1)
            actions = best_plan['actions'][t]
            for i, dev in enumerate(devices):
                status = "Charging ⚡" if i in actions else "Draining 🔋"
                schedule_data.append({"Device": dev.name, "Start": start_t, "Finish": end_t, "Status": status})
        
        df_gantt = pd.DataFrame(schedule_data)
        fig_gantt = px.timeline(df_gantt, x_start="Start", x_end="Finish", y="Device", color="Status", color_discrete_map={"Charging ⚡": PASTEL_GREEN, "Draining 🔋": PASTEL_RED}, title="Device Action Timeline")
        
        fig_gantt.update_layout(**chart_layout, xaxis=dict(tickformat="Step %H", tickmode='linear', dtick=3600000))
        fig_gantt.update_xaxes(showgrid=False)
        fig_gantt.update_yaxes(gridcolor='#EBEBEB', autorange="reversed")
        st.plotly_chart(fig_gantt, use_container_width=True)
        
        st.markdown("### Step-by-Step State Transitions")
        table_data = []
        for t in range(horizon):
            actions = best_plan['actions'][t]
            charging_devices = [devices[i].name for i in actions]
            table_data.append({"Time Step": f"T={t} → T={t+1}", "Action Taken": ", ".join(charging_devices) if charging_devices else "None (Idle)", "Resulting Batteries (%)": str(best_plan['states'][t+1])})
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("🌳 Color-Coded State-Space Search Tree")
        st.markdown("Visualizing the combinations of states and charging actions. **Each node is color-coded based on the action applied to reach it.**")
        
        # UI controls for Layout and Depth
        col1, col2 = st.columns([1, 2])
        with col1:
            tree_layout = st.radio("Select Layout Engine:", ["Hierarchical (Top-Down)", "Radial (Circular)"])
        with col2:
            tree_depth = st.slider("Select Tree Depth (Horizon)", min_value=1, max_value=3, value=2, 
                                   help="Keep this at 2 for the best visual clarity. Depth 3 will generate many nodes.")
        
        # Generate the graph and get the color mapping
        with st.spinner(f"Generating {tree_layout.split(' ')[0]} Tree Graph..."):
            tree_graph, action_colors, actions = planner.generate_state_tree(max_depth=tree_depth, layout=tree_layout)
            
            # --- Dynamic Legend for the Colors ---
            st.markdown("##### 🎨 Node Color Legend (Action Applied):")
            legend_cols = st.columns(len(actions) + 1)
            
            # Start Node Legend
            with legend_cols[0]:
                st.markdown(f'<div style="background-color:#F0F0EE; padding:10px; border-radius:5px; text-align:center; font-size:12px; color:#4A4A4A; border:1px solid #EBEBEB;">Start Node</div>', unsafe_allow_html=True)
            
            # Action Colors Legend
            for i, action in enumerate(actions):
                with legend_cols[i+1]:
                    action_name = "Idle" if not action else ", ".join([f"D{x+1}" for x in action])
                    hex_color = action_colors[action]
                    # Dynamic text color for readability
                    st.markdown(f'<div style="background-color:{hex_color}; padding:10px; border-radius:5px; text-align:center; font-size:12px; color:#4A4A4A; border:1px solid #EBEBEB;">{action_name}</div>', unsafe_allow_html=True)
            
            st.divider()
            
            # Render the Graph
            st.graphviz_chart(tree_graph, use_container_width=True)