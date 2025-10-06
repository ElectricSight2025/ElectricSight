function val = random_val_from_range(range)
    persistent initialized
    if isempty(initialized)
        rng(1234);
        initialized = true;
    end

    if length(range)==1
        val =  range(1);
    else
        val =  range(1) + (range(2) - range(1)) * rand();
    end
end