-- Kurasame (3-031R): When Kurasame enters the field, choose up to 2
-- Forwards opponent controls. Freeze them.
return {
    on_enter = function(ctx)
        for _, target in ipairs(ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2, up_to = true })) do
            target:freeze()
        end
    end,
}
