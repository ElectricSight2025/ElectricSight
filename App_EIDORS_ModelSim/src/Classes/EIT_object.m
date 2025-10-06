classdef EIT_object
    %EIT_OBJECT Define an object placed in the chamber
    %   object has the properties
    %       - cat : category of the object "allowed_categories" return valid categoriess
    %       - pos : position of the object
    %       - dim : dimension of the object
    %       - conduct :  layer conductivity of the object (for ex [0.1,1; 0.2,0.60] for a cell with 60% nucleus)
    %                    conduct(i,1): conduct layer i
    %                    conduct(i,2): is size ratio of layer i

    properties
        type = 'eit_object'
        cat % category of the object "allowed_categories"-method return valid categoriess
        pos  % position of the object
        dim  % dimension of the object
        conduct % layer conductivity of the object (for ex [0.1,1; 0.2,0.60] for a cell with 60% nucleus)
                % conduct(i,1): conduct layer i
                % conduct(i,2): is size ratio of layer i
    end

    properties (Access = protected)
        reset
    end

    properties (Access = private)
        OBJ_CATEGORIES ={'Cell', 'Sphere', 'Cylinder', 'Ellipse', 'Rectangle', 'CircleMixEllipse'}; %Object categoriess implemented
    end
    
    properties
        rotation_angle = 0;
    end

    methods
        function obj = EIT_object(varargin)
            %EIT_OBJECT Constructor Set object properties using varargin
            % 
            % if varargin is not passed default values will be set
            % varargin{1} >> has to have the following struct (given by the "get_struct_4_gui"-method):
            %    - Type % category of the objectsee "allowed_categories"-method. Default = 'Cell'
            %    - Position % Position of the object. Default = [0,0,0]
            %    - Dimensions % Dimension of object . Default = [0.1]
            %    - Conductivity %layer conductivity of the object (for ex [0.1,1; 0.2,0.60] for a cell with 60% nucleus)
            %                        conduct(i,1): conduct layer i
            %                        conduct(i,2): is size ratio of layer i
            %                   Default = [0.2] (equivalent to [0.2,1])
            if nargin==1
                var= varargin{1};
                obj.reset = false;
                obj.cat=var.Type; 
                obj.pos=str2num_array(var.Position); 
                obj.dim=str2num_array(var.Dimensions); 
                obj.conduct=str2num_array(var.Conductivity);
            else
                obj.reset = true;
                obj.cat=obj.OBJ_CATEGORIES{1}; % 'Cell'
                obj.pos=[0,0,0]; 
                obj.dim=[0.1, 0.0]; 
                obj.conduct=[0.2]; 
            end
            
        end

        function var = get_struct_4_gui(obj)
            %GET_STRUCT_4_GUI Return the object as a struct (this struct should be used to create an EIT_object)
            
            % attention here the order count
            var.Type        = obj.cat; 
            var.Position    = num_array2str(obj.pos); 
            var.Dimensions  = num_array2str(obj.dim); 
            var.Conductivity= num_array2str(obj.conduct); 
        end

        function format = get_format_4_gui(obj)
            %GET_FORMAT_4_GUI Return format of each field of the returned struct from "get_struct_4_gui"-method 

            % attention here the order count
            format={obj.OBJ_CATEGORIES, 'char', 'char', 'char' };
        end

        function obj=set.cat(obj, value)
            %SET.CAT Set category of the object

            % check if a valid object category has been passed
            if isempty(find(strcmp(obj.OBJ_CATEGORIES, value)))
                errordlg('wrong type/category value for the object');
                obj.cat= obj.OBJ_CATEGORIES{1}; % set default value
            else
                obj.cat= value;
            end
        end


        function obj=set.pos(obj, value)
            %SET.POS Set position of the object

            % check if the passed postion has 3 elements
            val= reshape(value,1,[]); %flatten the input array/vector
            if length(val)~=3 % if the length is different 
                warndlg('Position of object has been set to [0,0,0]');
                obj.pos= [0,0,0]; % set default value
            else
                obj.pos= val;
            end
        end

        function output = allowed_categories(obj)
            %ALLOWED_CATEGORIES Return the implemented object categories/types
            output =obj.OBJ_CATEGORIES;
        end

        function value = is_reset(obj)
            %IS_RESET Return if the present object has been resetted to default values
            value = obj.reset;
        end

        function func = object_func(obj, ratio)
            %OBJECT_FUNC Return a 3D function f(x,y,z) which assert if the pt (xyz) is contained in the object
            % the func return logical array of size (nb_points, 1)
            % ratio can be used to select a defined pourcentage of the object

            p = obj.pos;
            d = obj.dim*ratio*0.9; % d(1) is radius
            if length(d)==1
                d(2)=d(1);
            elseif d(2)==0
                d(2)=d(1);
            end

            type =obj.cat;
            switch type
                case obj.OBJ_CATEGORIES{1}%'Cell'
                    func = @(x,y,z) (x-p(1)).^2 + (y-p(2)).^2+(z-p(3)).^2 < d(1)^2;

                case obj.OBJ_CATEGORIES{2}%'Sphere'
                    func = @(x,y,z) (x-p(1)).^2 + (y-p(2)).^2+(z-p(3)).^2 < d(1)^2;
                    
                case obj.OBJ_CATEGORIES{3}%'Cylinder'
                    func = @(x,y,z) (x-p(1)).^2 + (y-p(2)).^2 < (ones(size(y))*d(1)).^2 & z>p(3);

                case obj.OBJ_CATEGORIES{4}%'Ellipse'
                    theta = deg2rad(obj.rotation_angle);
                    cth = cos(theta);
                    sth = sin(theta);
                    func = @(x,y,z) (( (x-p(1))*cth + (y-p(2))*sth)/d(1)).^2 + ...
                            ((-(x-p(1))*sth + (y-p(2))*cth)/d(2)).^2 < 1;

                case obj.OBJ_CATEGORIES{5}%'Rectangle'
                    theta = deg2rad(obj.rotation_angle);
                    cth = cos(theta);
                    sth = sin(theta);
                    x_rot = @(x,y) (x-p(1))*cth + (y-p(2))*sth;
                    y_rot = @(x,y) -(x-p(1))*sth + (y-p(2))*cth;
                    func = @(x,y,z) abs(x_rot(x,y)) < d(1)/2 & abs(y_rot(x,y)) < d(2)/2;

                %case obj.OBJ_CATEGORIES{6} % 'EllipseMixCircle'
                  %  theta = deg2rad(obj.rotation_angle);
                  %  cth = cos(theta);
                   % sth = sin(theta);
                   % func = @(x,y,z) (( (x-p(1))*cth + (y-p(2))*sth)/d(1)).^2 + ...
                          %  ((-(x-p(1))*sth + (y-p(2))*cth)/d(2)).^2 < 1;

            end
        end
        
        function conduct = get_conduct_data(obj, fmdl)
            %GET_CONDUCT_DATA Return a conductivity vector/array correspoding to the object for the passed fmdl (from EIDORS)
            %   the length of thh vector correxpond to the nb of FEM elems contained
            %   in that fmdl
            %   conductivity array is : 
            %             conduct(1:nb_elems, i) = conduct of layer i

            for layer=1:size(obj.conduct,1)
                % generating the whole random cell (cytoplasm)
                layer_conduct = obj.conduct(layer,1);
                if size(obj.conduct,2)>1
                    layer_ratio = obj.conduct(layer,2);
                else
                    layer_ratio = 1;
                end

                select_fcn = obj.object_func(layer_ratio);
                % to simplify
                conduct(:,layer) = (elem_select(fmdl, select_fcn)~=0)*layer_conduct;
            end
            
        end

        function add_text= get_add_text(obj, chamber, index)
            % GET_ADD_TEXT return the additional text for fem construction of the object
            add_text= '';
            % i= num2str(index)
            object= ['object' num2str(index)];
            xc=num2str(obj.pos(1));
            yc=num2str(obj.pos(2));
            zc=num2str(obj.pos(3));
            % d = obj.dim*ratio; % d(1) is radius
            radius= num2str(obj.dim(1));
            type =obj.cat;
            
            box= chamber.box_limits();
            zmax= num2str(box(3,2));
            shape = chamber.shape_for_ng(object, 0.999);

            switch type
                case obj.OBJ_CATEGORIES{1}%'Cell'
                    add_text= [
                        shape ...
                        'solid ', object, 'Sph = sphere(', xc, ',', yc, ',', zc, ';', radius, ');\n'...
                        'solid ', object, 'MainobjSph = mainobj', object, ' and ', object, 'Sph' ';\n'...
                        'tlo ', object, 'MainobjSph', '; \n'];

                case obj.OBJ_CATEGORIES{2}%'Sphere'
                    add_text= [
                        shape ...
                        'solid ', object, 'Sph = sphere(', xc, ',', yc, ',', zc, ';', radius, ');\n'...
                        'solid ', object, 'MainobjSph = mainobj', object, ' and ', object, 'Sph' ';\n'...
                        'tlo ', object, 'MainobjSph', '; \n'];
                    
                case obj.OBJ_CATEGORIES{3}%'Cylinder'
                    add_text=[
                        shape ...
                        'solid ', object, '_wall_cyc = cylinder (0,0,0; 0,0,1;' radius ');\n' ...
                        'solid ', object, '_top_cyc = plane(0,0,' zmax ';0,0,1);\n' ...
                        'solid ', object, '_bottom_cyc = plane(0,0,' zc ';0,0,-1);\n' ...
                        'solid ', object, '_mainobj_cyc = mainobj', object, ' and ', object, '_wall_cyc and ', object, '_top_cyc and ', object, '_bottom_cyc' ';\n'...
                        'tlo ', object, '_mainobj_cyc', ';\n'];
                case obj.OBJ_CATEGORIES{4} % Ellipse
                    d1 = num2str(obj.dim(1));
                    d2 = num2str(obj.dim(2));
                    add_text = [
                        shape ...
                        'solid ', object, '_ell = transform( scale(', d1, ',', d2, ',1)) { sphere(', xc, ',', yc, ',', zc, ';1); };\n' ...
                        'solid ', object, '_mainobj_ell = mainobj', object, ' and ', object, '_ell;\n' ...
                        'tlo ', object, '_mainobj_ell;\n'];

                case obj.OBJ_CATEGORIES{5} % Rectangle
                    dx = num2str(obj.dim(1)/2);
                    dy = num2str(obj.dim(2)/2);
                    add_text = [
                        shape ...
                        'solid ', object, '_rect = orthobrick(', num2str(obj.pos(1)-obj.dim(1)/2), ',', num2str(obj.pos(2)-obj.dim(2)/2), ',0; ' ...
                        num2str(obj.pos(1)+obj.dim(1)/2), ',', num2str(obj.pos(2)+obj.dim(2)/2), ',', zmax, ');\n' ...
                        'solid ', object, '_mainobj_rect = mainobj', object, ' and ', object, '_rect;\n' ...
                        'tlo ', object, '_mainobj_rect;\n'];

                %case obj.OBJ_CATEGORIES{6} % 'EllipseMixCircle'
                   % d1 = num2str(obj.dim(1));
                   % d2 = num2str(obj.dim(2));
                   % add_text = [
                       % shape ...
                       % 'solid ', object, '_emc = transform( scale(', d1, ',', d2, ',1)) { sphere(', xc, ',', yc, ',', zc, ';1); };\n' ...
                       % 'solid ', object, '_mainobj_emc = mainobj', object, ' and ', object, '_emc;\n' ...
                       % 'tlo ', object, '_mainobj_emc;\n'];
                    
            end
        end

        function obj = generate_random(obj, user_entry, chamber)
    % Generate random object (with random position, size, and conduct)

            obj.cat = user_entry.objectType; % Set shape
            obj.pos = chamber.get_random_pt(); % Random position
            

    % Generate random dimensions
            switch obj.cat
                case {'Cell', 'Sphere'}
            % circle/sphere：only use first row
                    obj.dim = random_val_from_range(user_entry.objectDimRange(1,:));
                case {'Ellipse', 'Rectangle'}
            % ell/rec：two rows（long axis and short axis）
                    long_axis = random_val_from_range(user_entry.objectDimRange(1,:));
                    if size(user_entry.objectDimRange,1) >=2
                        short_axis = random_val_from_range(user_entry.objectDimRange(2,:));
                        if rand() < 0.5
                            long_axis = short_axis;
                        end
                    else
                        short_axis = long_axis;
                    end
                    obj.dim = [long_axis, short_axis];
                    obj.rotation_angle=rand() * 180;
                    disp(['a = ', num2str(long_axis), ', b = ', num2str(short_axis)]);

                %case 'EllipseMixCircle'
            % 新类型：一半概率生成圆，一半生成椭圆
                   % long_axis = random_val_from_range(user_entry.objectDimRange(1,:));
                    
                  %  if rand() < 0.5 
                   %     short_axis = long_axis; % generate circle
                  %  else
                   %     if size(user_entry.objectDimRange,1) >=2
                        %    short_axis = random_val_from_range(user_entry.objectDimRange(2,:));
                    %    else
                       %     short_axis = long_axis * (0.5 + 0.5*rand());
                     %   end
                   % end

            % force long axis >= short axis（if dont want b > a）
                   % if short_axis > long_axis
                    %    tmp = long_axis;
                     %   long_axis = short_axis;
                      %  short_axis = tmp;
                    %end

                    %obj.dim = [long_axis, short_axis];
                    %obj.rotation_angle = rand() * 180;


                case 'Cylinder'
            % cylinder：first row R，second height
                    obj.dim(1) = random_val_from_range(user_entry.objectDimRange(1,:)); % R
                    if size(user_entry.objectDimRange,1) >=2
                        cylinder_height = random_val_from_range(user_entry.objectDimRange(2,:)); % height
                    else
                        cylinder_height = obj.dim(1);
                    end

            % adjust Z-code
                    ch_limits = chamber.box_limits();
                    if cylinder_height > chamber.boxSize(3)
                        obj.pos(3) = ch_limits(3,1);
                    else
                        obj.pos(3) = ch_limits(3,2) - cylinder_height;
                    end
                    obj.dim(2) = cylinder_height; % save height
            end

    % Generate random conductivities
            range_conduct = user_entry.objectConductRange;
            for layer = 1:size(range_conduct,1)
                obj.conduct(layer,1) = random_val_from_range(range_conduct(layer,1:2));
                obj.conduct(layer,2) = range_conduct(layer,3);
            end
        end

    end
end


