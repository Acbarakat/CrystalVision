-- Garuda (III) (18-073H): Warp 5 -- 《雷》《雷》
-- When Garuda (III) enters the field, break all the Forwards other than Garuda
-- (III).
-- BLOCKED (not scripted): "Warp 5 -- 《雷》《雷》" (Warp is not modelled)
return {
    on_enter = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", exclude_self = true })) do
            forward:destroy()
        end
    end,
}
