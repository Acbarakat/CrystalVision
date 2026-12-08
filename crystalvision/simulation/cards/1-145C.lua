return { activated = { dull_source = true, on_resolve = function(ctx)
    local target = ctx:choose_backup(); if target then target:activate() end
end } }
