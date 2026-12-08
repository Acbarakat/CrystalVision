-- Baralai: 《Dull》, put Baralai into the Break Zone: Choose up to 2 Forwards.
-- Activate them.
return { activated = { dull_source = true, discard_source = true,
    on_resolve = function(ctx)
        for _, target in ipairs(ctx:choose_targets({ kind = "Forward", count = 2, up_to = true })) do
            target:activate()
        end
    end } }
