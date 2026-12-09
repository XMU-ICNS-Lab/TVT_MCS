%two users，one server
%users apply PDS-learning
%server applies Q-learning，accumulative scenario
clear all; clc;
m=2;
A=[0,1,2,3,4,5,6,7,8,9,10];   %action set of the user
B=0:2:50;  %action set of the server
H=[1, 10];   %set of SNR
Ph=[0.1 0.9];    
Vmax=5;
V=[0, 1, 2, 3, 4, Vmax];     % vehicle speed
Pv1=[0.02 0.04 0.3 0.3 0.3 0.04];  
Pv2=Pv1; 

yn=randint(1,1,[1,length(B)]);
Pmax=B(yn);
Price=[0,Pmax, Pmax+0.5,Pmax+1,Pmax+1.5,Pmax+2,Pmax+2.5,Pmax+3,Pmax+3.5,Pmax+4,Pmax+4.5,Pmax+5 ];
C1=1;  %cost
C2=1;
explore=0.001;
beta=10;
gamma=0.9;
Num_state=m*length(A);

Delta=0.8;                 %discount factor
alpha=0.7;                 %learning factor
Max_episode=200;         
Time_step=500;         
epsilon=0.1;             

for episode=1:Max_episode
 
    Q1=zeros(length(B),length(H),length(A));
    Q2=zeros(length(B),length(H),length(A));
    Q=zeros(Num_state, length(B));
  
    yn=randint(1,1,[1,length(B)]);
    Pmax=B(yn);
    Price=[0,Pmax, Pmax+0.5,Pmax+1,Pmax+1.5,Pmax+2,Pmax+2.5,Pmax+3,Pmax+3.5,Pmax+4,Pmax+4.5,Pmax+5 ];

    h1=randsrc(1,1,[H; Ph]);hh1=find(H(:)==h1);
    h2=randsrc(1,1,[H; Ph]);hh2=find(H(:)==h2);
    
    v1=randsrc(1,1,[V; Pv1]);v2=randsrc(1,1,[V; Pv2]);
    
    x1=randint(1,1,[1,length(A)]);x2=randint(1,1,[1,length(A)]);
  
    for step=1:Time_step
         %state of the user
         sn1=[yn, hh1];
         sn2=[yn, hh2];
         sn=x1+x2;
 
         xy1=action(step, A, sn1, Q1); 
         xy2=action(step, A, sn2, Q2); 

         yyn=actionS(step, sn, B, Q) ;
         Pmax=B(yyn);
         Price=[0,Pmax, Pmax+0.5,Pmax+1,Pmax+1.5,Pmax+2,Pmax+2.5,Pmax+3,Pmax+3.5,Pmax+4,Pmax+4.5,Pmax+5 ];
         
         syn=xy1+xy2;
         %utility of the server
         u=beta*(A(xy1)+A(xy2))--Price(xy1)-Price(xy2);
         %utility of the user
         u_user1=Price(xy1)-C1*A(xy1)/h1;
         u_user2=Price(xy2)-C2*A(xy2)/h2;

        v1=randsrc(1,1,[V; Pv1]); [hy1,Ph1]=channels(v1,h1,gamma,Vmax, H);hhy1=find(H(:)==hy1);sdn1=[yn, hhy1]; %中间状态

        v2=randsrc(1,1,[V; Pv2]);[hy2,Ph2]=channels(v2,h2,gamma,Vmax, H);hhy2=find(H(:)==hy2);sdn2=[yn, hhy2]; %中间状态

         syn1=[yyn hhy1]; 
         syn2=[yyn hhy2]; 

         Q1(sdn1(1,1),sdn1(1,2),xy1)=(1-alpha)* Q1(sdn1(1,1),sdn1(1,2),xy1)+alpha*(u_user1+Delta*max(Q1(syn1(1,1),syn1(1,2), :)));
         Q2(sdn2(1,1),sdn2(1,2),xy2)=(1-alpha)* Q2(sdn2(1,1),sdn2(1,2),xy2)+alpha*(u_user2+Delta*max(Q2(syn2(1,1),syn2(1,2), :)));
         
         Q(sn,yyn)=(1-alpha)* Q(sn,yyn)+alpha*(u+Delta*max(Q(syn, :)));

         for i=1:1:length(B)
             Pmax=B(i);
             Price=[0,Pmax, Pmax+0.5,Pmax+1,Pmax+1.5,Pmax+2,Pmax+2.5,Pmax+3,Pmax+3.5,Pmax+4,Pmax+4.5,Pmax+5 ];
             for j=1:1:length(H)
                 for k=1:1:length(A)
                     sum_step1=0;
                      sum_step2=0;
                     for l=1:1:length(H)
                         sum_step1=sum_step1+Ph1(j,l)*Q1(i,l,k);
                         sum_step2=sum_step2+Ph2(j,l)*Q2(i,l,k);
                     end
                     Q1(i,j,k)=sum_step1;
                     Q2(i,j,k)=sum_step2;
                 end
             end
         end
               
         hh1=hhy1;
         hh2=hhy2;
         x1=xy1;
         x2=xy2;
         yn=yyn;

         U1(step,episode)=u;
         U_user1(step,episode)=u_user1;
         U_user2(step,episode)=u_user2;
         action_server1(step,episode)= yyn;
         action_user1(step,episode)=xy1;
         action_user2(step,episode)=xy2;
         state(step,episode)=sn;
    end
end

state=sum(state,2)/Max_episode;
U1=sum(U1,2)/Max_episode;
U_user1=sum(U_user1,2)/Max_episode;
U_user2=sum(U_user2,2)/Max_episode;
action_user1=sum(action_user1,2)/Max_episode;
action_user2=sum(action_user2,2)/Max_episode;
action_server1=sum(action_server1,2)/Max_episode;
for i=1:1:Time_step
    num_Action1(i,1)=action_user1(i);
    num_Action1(i,2)=action_user2(i);
    num_user(i,1)=U_user1(i);
    num_user(i,2)=U_user2(i);
end

save ser_user2_41;