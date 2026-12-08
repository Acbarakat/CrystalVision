return { activated = { dull_source = true, discard_source = true,
    on_resolve = function(ctx)
        for _, target in ipairs(ctx:choose_forwards(2)) do target:activate() end
    end } }
