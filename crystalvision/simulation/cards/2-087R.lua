-- Hashmal, Bringer of Order: Name 1 Job or 1 Element. Until the end of the
-- turn, all Forwards you control gain +1000 power and the named Job or
-- Element (added to their own; the Forwards on the field as it resolves).
return {
    on_play = function(ctx)
        local naming = ctx:choose_option({ "Name 1 Job", "Name 1 Element" })
        local job, element
        if naming == 1 then
            job = ctx:name_job()
        else
            element = ctx:choose_element(false)
        end
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine" })) do
            forward:gain_power(1000)
            if job then forward:gain_job(job) else forward:gain_element(element) end
        end
        if element then ctx:enforce_field_limits() end
    end,
}
