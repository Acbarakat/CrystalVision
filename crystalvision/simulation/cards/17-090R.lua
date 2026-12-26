-- Ixion (17-090R): If you cast Ixion, you may pay an extra 《雷》《2》.
-- Break all the Forwards of cost 2 or less. If you paid the extra cost, break
-- all the Forwards of cost 3 or less instead.
-- BLOCKED (not scripted): "If you cast Ixion, you may pay an extra 《雷》《2》 ...
-- break all the Forwards of cost 3 or less instead." (needs an optional extra
-- cost paid at casting)
return {
    on_play = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", max_cost = 2 })) do
            forward:destroy()
        end
    end,
}
